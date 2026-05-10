#!/usr/bin/env python3
"""
prune_compressed_model.py

Standalone script to load a compressed checkpoint produced by the project,
decode weights, update the compressed model, then apply pruning and finetune
the compressed model. This does not modify `inference.py` or `main.py`.

Usage example:
  python scripts/prune_compressed_model.py \
    --state_path saved_models/small_rank_277/deit_small_patch16_224.pth \
    --model_name deit_small_patch16_224 --batch_size 256 --device cuda:0 \
    --target_sparsity 0.8 --steps 4 --finetune_epochs 3

"""
import argparse
import os
import sys
import torch
import torch.nn as nn
import torch.nn.utils.prune as prune
import torch.optim as optim
from tqdm import tqdm

# repo imports
# Ensure the repository root is on sys.path so `from src...` imports work
repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)

from src.models import get_models, get_encoder_decoders
from src.utils.model_utils import process_model_blocks, update_model_weights, get_layer_names
from src.utils.data_utils import get_dataloaders_imagenet, get_dataloaders_cifar10
from src.utils.metrics import seed_everything, evaluate_new_mixed


def change_to_half(compressed_model):
    # match inference.py behaviour: convert LayerNorm params, pos_embed, cls_token, biases to half
    for module in compressed_model.modules():
        if isinstance(module, nn.LayerNorm):
            if module.weight is not None:
                module.weight.data = module.weight.data.half()
            if module.bias is not None:
                module.bias.data = module.bias.data.half()

    if hasattr(compressed_model, 'pos_embed'):
        compressed_model.pos_embed.data = compressed_model.pos_embed.data.half()
    if hasattr(compressed_model, 'cls_token'):
        compressed_model.cls_token.data = compressed_model.cls_token.data.half()

    for name, param in compressed_model.named_parameters():
        if 'bias' in name and param is not None:
            param.data = param.data.half()


def ensure_weights_are_parameters(model, device):
    for name, module in model.named_modules():
        if hasattr(module, 'weight'):
            w = getattr(module, 'weight')
            if isinstance(w, torch.Tensor) and not isinstance(w, nn.Parameter):
                # make a contiguous clone to avoid view/stride problems during pruning
                param = nn.Parameter(w.contiguous().to(device).clone())
                setattr(module, 'weight', param)
        # ensure bias param devices
        if hasattr(module, 'bias') and isinstance(module.bias, nn.Parameter):
            module.bias.data = module.bias.data.to(device)


def collect_prunable_parameters(model, skip_head=True):
    params = []
    for name, module in model.named_modules():
        # do not prune any normalization layers (LayerNorm, BatchNorm, GroupNorm, etc.)
        cls_name = module.__class__.__name__
        if 'Norm' in cls_name:
            continue
        # prefer to prune the underlying original parameter if it exists (weight_orig),
        # otherwise prune the current 'weight' parameter. This allows multiple pruning
        # iterations to work: after a pruning step modules may expose 'weight_orig'.
        target_name = None
        if hasattr(module, 'weight_orig') and isinstance(getattr(module, 'weight_orig'), nn.Parameter):
            target_name = 'weight_orig'
        elif hasattr(module, 'weight') and isinstance(getattr(module, 'weight'), nn.Parameter):
            target_name = 'weight'

        if target_name is not None:
            if skip_head and ('head' in name or 'classifier' in name):
                continue
            params.append((module, target_name))
    return params


def apply_global_pruning(model, amount=0.5, skip_head=True):
    params = collect_prunable_parameters(model, skip_head=skip_head)
    if len(params) == 0:
        raise RuntimeError("No parameters found to prune. This can happen if all prunable params were converted to non-Parameter tensors or filtered out (e.g. norms/head).\n"
                           "Check collect_prunable_parameters filters and module dtypes.")

    # Ensure parameter tensors are contiguous and independent (not views). Support both
    # 'weight' and 'weight_orig' attribute names returned by collect_prunable_parameters.
    for module, name in params:
        p = getattr(module, name)
        if isinstance(p, nn.Parameter):
            if not p.data.is_contiguous():
                # replace with contiguous clone
                newp = nn.Parameter(p.data.contiguous().clone())
                setattr(module, name, newp)

    prune.global_unstructured(
        params,
        pruning_method=prune.L1Unstructured,
        amount=amount
    )


def zero_pruned_grads(model):
    for module in model.modules():
        if hasattr(module, 'weight_orig') and hasattr(module, 'weight_mask'):
            if module.weight_orig.grad is not None:
                module.weight_orig.grad.data.mul_(module.weight_mask.to(module.weight_orig.grad.dtype))


def print_sparsity(model):
    total = 0
    zeros = 0
    for name, p in model.named_parameters():
        if p.numel() == 0:
            continue
        if 'weight' in name:
            total += p.numel()
            zeros += int((p == 0).sum().item())
    print(f"Sparsity: {zeros}/{total} ({100.0 * zeros/total:.2f}%)")


def finetune_model(model, train_loader, val_loader, device, epochs=3, lr=1e-4, wd=1e-4, teacher=None, mp=False):
    model.to(device)
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs), eta_min=1e-6)

    for epoch in range(epochs):
        model.train()
        pbar = tqdm(train_loader, desc=f'Finetune epoch {epoch+1}/{epochs}')
        for imgs, targets in pbar:
            imgs = imgs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            optimizer.zero_grad()
            # use autocast when mixed precision is requested to avoid dtype mismatches
            with torch.cuda.amp.autocast(enabled=mp):
                outputs = model(imgs)
            loss = nn.functional.cross_entropy(outputs, targets)

            # optional KD
            if teacher is not None:
                # compute teacher logits in the same autocast context for consistency
                with torch.no_grad():
                    with torch.cuda.amp.autocast(enabled=mp):
                        t_logits = teacher(imgs.to(device))
                T = 1.0
                kd_loss = nn.functional.kl_div(
                    nn.functional.log_softmax(outputs / T, dim=1),
                    nn.functional.softmax(t_logits / T, dim=1),
                    reduction='batchmean'
                ) * (T * T)
                loss = 0.5 * loss + 0.5 * kd_loss

            loss.backward()
            zero_pruned_grads(model)
            optimizer.step()

            pbar.set_postfix(loss=loss.item())

        scheduler.step()
        val_acc = evaluate_new_mixed(val_loader, model, iters=-1, mp=mp)
        print(f"Epoch {epoch+1} validation acc: {val_acc:.2f}%")

    return model


def iterative_prune_then_finetune(model, train_loader, val_loader, device, target_sparsity=0.8, steps=4, finetune_epochs=3, lr=1e-4, mp=False):
    current = 0.0
    for i in range(steps):
        incremental = (target_sparsity - current) / (steps - i)
        new_total = current + incremental
        print(f"Iteration {i+1}/{steps}: pruning total {new_total:.4f} (increment {incremental:.4f})")
        apply_global_pruning(model, amount=new_total, skip_head=True)
        print_sparsity(model)

        finetune_model(model, train_loader, val_loader, device, epochs=finetune_epochs, lr=lr, mp=mp)
        current = new_total

    # make pruning permanent
    for module, _ in collect_prunable_parameters(model, skip_head=False):
        if hasattr(module, 'weight_mask'):
            try:
                prune.remove(module, 'weight')
            except Exception:
                pass
    print("Converted pruning masks to permanent zeros.")
    print_sparsity(model)
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--state_path', type=str, required=True)
    parser.add_argument('--model_name', type=str, default='deit_small_patch16_224')
    parser.add_argument('--dataset', type=str, default='imagenet', choices=['imagenet','cifar10'])
    parser.add_argument('--batch_size', type=int, default=280)
    parser.add_argument('--device', type=str, default='cuda:0')
    parser.add_argument('--rank', type=int, default=277)
    parser.add_argument('--total_blocks', type=int, default=12)
    parser.add_argument('--mixed_precision', action='store_true')
    parser.add_argument('--target_sparsity', type=float, default=0.8)
    parser.add_argument('--steps', type=int, default=4)
    parser.add_argument('--finetune_epochs', type=int, default=1)
    args = parser.parse_args()

    seed_everything()
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')

    state = torch.load(args.state_path, map_location=device)

    args.hidden_dim = 768 if 'base' in args.model_name else 384

    # build models
    model, compressed_model = get_models(args)

    selected_layers = get_layer_names(args)

    original_weights, input_seq_lens = process_model_blocks(model, compressed_model, args, selected_layers=selected_layers, skip_qkv=args.skip_qkv if hasattr(args,'skip_qkv') else False)

    # dataloaders
    if args.dataset == 'imagenet':
        train_loader, val_loader = get_dataloaders_imagenet(args.batch_size)
    else:
        train_loader, val_loader = get_dataloaders_cifar10(args.batch_size)

    # encoders/decoders
    encoders, decoders = get_encoder_decoders(selected_layers, input_seq_lens, args)
    for key in encoders.keys():
        encoders[key].load_state_dict(state['encoder_states'][key])
        decoders[key].load_state_dict(state['decoder_states'][key])

    compressed_model.load_state_dict(state['model_state_dict'])
    # Only convert selected params to half when mixed precision is requested
    if args.mixed_precision:
        change_to_half(compressed_model)

    # decode weights and update compressed model
    decoded_weights = {}
    for key in decoders.keys():
        decoded_weights[key] = decoders[key](encoders[key](original_weights[key].to(device)))

    update_model_weights(compressed_model, decoded_weights, total_blocks=args.total_blocks, selected_layers=selected_layers, skip_qkv=args.skip_qkv if hasattr(args,'skip_qkv') else False, hidden_dim=args.hidden_dim)

    # ensure parameters are nn.Parameter where needed
    ensure_weights_are_parameters(compressed_model, device)

    # optional: set teacher to original model for distillation
    teacher = model.eval().to(device)

    # pruning + finetune
    pruned = iterative_prune_then_finetune(compressed_model, train_loader, val_loader, device,
                                           target_sparsity=args.target_sparsity, steps=args.steps, finetune_epochs=args.finetune_epochs, lr=1e-4, mp=args.mixed_precision)

    # save final pruned model
    out_path = os.path.splitext(args.state_path)[0] + f"_pruned_{int(args.target_sparsity*100)}.pth"
    torch.save({'model_state_dict': pruned.state_dict()}, out_path)
    print('Saved pruned model to', out_path)


if __name__ == '__main__':
    main()
