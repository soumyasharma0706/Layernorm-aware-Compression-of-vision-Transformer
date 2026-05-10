# training/engine.py
import torch
import pandas as pd
from tqdm import tqdm
from argparse import Namespace
from torch.nn import functional as F
from torch.cuda.amp import autocast, GradScaler
from src.utils import update_model_weights
from src.utils import AverageMeter, evaluate_new_mixed
from timm.loss import SoftTargetCrossEntropy
from timm.data import Mixup
import wandb
import math
import time

# Setup mixup function arguments (default values; main.py can override)
m_args = Namespace(
    mixup=0.8,
    cutmix=1.0,
    cutmix_minmax=None,
    mixup_prob=1.0,
    mixup_switch_prob=0.5,
    mixup_mode='batch',
    smoothing=0.1,
    nb_classes=1000  # ImageNet with 1000 classes by default
)

mixup_fn = Mixup(
    mixup_alpha=m_args.mixup,
    cutmix_alpha=m_args.cutmix,
    cutmix_minmax=m_args.cutmix_minmax,
    prob=m_args.mixup_prob,
    switch_prob=m_args.mixup_switch_prob,
    mode=m_args.mixup_mode,
    label_smoothing=m_args.smoothing,
    num_classes=m_args.nb_classes
)


def initial_fit(encoders,
                decoders,
                original_weights,
                model_to_mask,
                args):
    """
    Initial fitting of encoder/decoders to reconstruct original weights.

    Parameters:
        encoders: dict mapping layer keys -> encoder modules (nn.Module)
        decoders: dict mapping layer keys -> decoder modules (nn.Module)
        original_weights: dict mapping layer keys -> original weight tensors (torch.Tensor)
            These can be either CPU tensors or already on device; we'll move to args.device.
        model_to_mask: the model whose parameters we'll apply masking to (typically model_copy or backbone).
        args: argument namespace with fields:
            - lr
            - initial_iters
            - device
            - prune_threshold (float)
            - use_wandb (bool)
    """
    device = args.device if hasattr(args, "device") else ("cuda" if torch.cuda.is_available() else "cpu")
    # collect encoder/decoder params
    params = []
    for module in encoders.values():
        params += list(module.parameters())

    for module in decoders.values():
        params += list(module.parameters())

    optimizer = torch.optim.Adam(params, lr=(args.lr * 10 if hasattr(args, "lr") else 1e-3))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.initial_iters), eta_min=1e-6)

    # Move original weights to device (work on local copies to avoid accidental global modification)
    orig_w = {}
    for k, v in original_weights.items():
        orig_w[k] = v.to(device)

    # Put encoders and decoders to train mode & to device
    for k in encoders.keys():
        encoders[k].to(device).train()
        decoders[k].to(device).train()

    print('Initial fitting of encoder/decoder...')
    pbar = tqdm(range(args.initial_iters), desc="initial_fit")
    for it in pbar:
        optimizer.zero_grad()
        loss = 0.0

        # accumulate mse losses over all selected original weights
        for key, value in orig_w.items():
            encoded_value = encoders[key](value)
            decoded_value = decoders[key](encoded_value)
            loss = loss + F.mse_loss(decoded_value, value)

        loss.backward()

        # step optimizer
        optimizer.step()
        scheduler.step()

        # After update: apply pruning/masking to model_to_mask parameters (so mask persists)
        if hasattr(args, "prune_threshold") and args.prune_threshold is not None and args.prune_threshold > 0:
            threshold = args.prune_threshold
            total_masked = 0
            total_params = 0
            with torch.no_grad():
                for name, param in model_to_mask.named_parameters():
                    if param.requires_grad and param.dim() >= 1 and 'weight' in name:
                        # Compute importance. Using abs(weight * grad) is noisy during initial_fit where grad for backbone may be None.
                        # Here we use abs(weight) as a safe default for initial fit. You can choose other formulas.
                        importance = torch.abs(param)  # shape: ...
                        mask = (importance >= threshold).to(param.dtype)
                        # apply mask
                        param.mul_(mask)
                        total_masked += mask.sum().item()
                        total_params += mask.numel()

            # compute sparsity: fraction of params that are zero (masked out)
            sparsity = 1.0 - (total_masked / total_params) if total_params > 0 else 0.0
        else:
            sparsity = 0.0

        # WandB logging (if enabled)
        if getattr(args, "use_wandb", False):
            wandb.log({
                "initial_fit/mse_loss": loss.item(),
                "initial_fit/prune_sparsity": sparsity,
                "initial_fit/iter": it,
                "initial_fit/lr": optimizer.param_groups[0]["lr"]
            })

        pbar.set_postfix({'mse_loss': f'{loss.item():.6f}', 'sparsity': f'{sparsity:.4f}'})


def calculate_distillation_loss(original_model, predictions, images, T=1.0):
    """
    The paper uses a distillation style loss. This calculates KL divergence
    between predictions and teacher (original_model) outputs.
    """
    with torch.no_grad():
        target_predictions = original_model(images)

    distillation_loss = F.kl_div(
        F.log_softmax(predictions / T, dim=1),
        F.log_softmax(target_predictions / T, dim=1),
        reduction='sum',
        log_target=True
    ) * (T * T) / predictions.numel()
    return distillation_loss


def knowledge_distillation_loss(teacher_model, inputs, outputs_kd, T=1.0):
    with torch.no_grad():
        teacher_outputs = teacher_model(inputs)
    distillation_loss = F.kl_div(
        F.log_softmax(outputs_kd / T, dim=1),
        F.log_softmax(teacher_outputs / T, dim=1),
        reduction='sum',
        log_target=True
    ) * (T * T) / outputs_kd.numel()
    return distillation_loss


def _apply_prune_mask_to_model(model, threshold):
    """
    Apply pruning mask to model parameters based on importance measure.
    Returns global sparsity (fraction of parameters that are zero).
    """
    total_masked = 0
    total_params = 0
    with torch.no_grad():
        for name, param in model.named_parameters():
            if param.requires_grad and param.dim() >= 1 and 'weight' in name:
                # Importance measure: absolute weight magnitude (stable)
                importance = torch.abs(param)
                mask = (importance >= threshold).to(param.dtype)
                param.mul_(mask)
                total_masked += mask.sum().item()
                total_params += mask.numel()

    sparsity = 1.0 - (total_masked / total_params) if total_params > 0 else 0.0
    return sparsity


def train_one_epoch(epoch,
                    encoders,
                    decoders,
                    original_model,
                    model_copy,
                    original_weights,
                    train_loader,
                    val_loader,
                    optimizer,
                    scheduler,
                    scaler,
                    args,
                    csv_metrics,
                    best_acc,
                    optimizer_finetune=None,
                    scheduler_finetune=None,
                    selected_layers=None):
    """
    One epoch training:
      - Reconstruct weights using encoders/decoders
      - Update model_copy weights with decoded weights via update_model_weights
      - Compute classification loss + optional distillation + mse reconstruction weight
      - Backprop and optimizer step (with AMP support)
      - Optionally apply pruning mask after optimizer step
      - Periodically evaluate on val_loader and save best models
    """
    device = args.device if hasattr(args, "device") else ("cuda" if torch.cuda.is_available() else "cpu")
    pbar = tqdm(train_loader, total=len(train_loader), desc=f"Epoch {epoch+1}")
    loss_meter = AverageMeter()
    acc_meter = AverageMeter()

    model_copy.train()

    if args.mixup:
        # override m_args.num_classes if dataset differs
        criterion = SoftTargetCrossEntropy()
    else:
        criterion = None

    # Make sure encoders/decoders are in train mode and on device
    for key in original_weights.keys():
        encoders[key].train()
        decoders[key].train()
        encoders[key].to(device)
        decoders[key].to(device)

    # Move original_weights to device for decoding (do not mutate original dict in caller)
    orig_w = {k: v.to(device) for k, v in original_weights.items()}

    for b_idx, (input_images, target_labels) in enumerate(pbar):
        # forward pass with AMP
        with autocast(enabled=args.mixed_precision):
            # Reconstruct all required weights, accumulate mse reconstruction loss
            mse_loss = 0.0
            decoded_weights = {}
            for key, value in orig_w.items():
                encoded_value = encoders[key](value)
                decoded_value = decoders[key](encoded_value)
                mse_loss = mse_loss + F.mse_loss(decoded_value, value)
                decoded_weights[key] = decoded_value

            # Update model_copy in-place with decoded weights before forward
            update_model_weights(model_copy, decoded_weights,
                                 total_blocks=args.total_blocks,
                                 selected_layers=selected_layers,
                                 skip_qkv=args.skip_qkv,
                                 hidden_dim=args.hidden_dim)

            input_images = input_images.to(device, non_blocking=True)
            target_labels = target_labels.to(device, non_blocking=True)

            if args.mixup and (input_images.shape[0] % 2 == 0):
                input_images, target_labels = mixup_fn(input_images, target_labels)

            all_pred = model_copy(input_images)
            prediction = all_pred

            # compute classification loss
            if args.mixup:
                loss_ce = criterion(prediction, target_labels)
            else:
                if len(target_labels.shape) == 1:
                    loss_ce = F.cross_entropy(prediction, target_labels, label_smoothing=0.1)
                else:
                    loss_ce = F.cross_entropy(prediction, target_labels)

            # total loss: combine reconstruction MSE and classification CE
            loss = args.mse_weight * mse_loss + args.ce_weight * loss_ce

            if args.distillation_weight > 0:
                loss_distillation = calculate_distillation_loss(original_model, all_pred, input_images)
                loss = loss + args.distillation_weight * loss_distillation

        # zero grads and backprop
        optimizer.zero_grad()
        if args.finetune_other_params and optimizer_finetune is not None:
            optimizer_finetune.zero_grad()

        scaler.scale(loss).backward()

        # optimizer steps
        scaler.step(optimizer)
        if args.finetune_other_params and optimizer_finetune is not None:
            scaler.step(optimizer_finetune)
        scaler.update()

        # Optionally apply pruning mask AFTER optimizer updates (so zeros persist)
        pruning_sparsity = None
        if getattr(args, "prune_threshold", None) is not None and args.prune_threshold > 0.0:
            pruning_sparsity = _apply_prune_mask_to_model(model_copy, args.prune_threshold)

        # update meters
        loss_meter.update(loss.item())
        if not args.mixup:
            acc = prediction.argmax(1).eq(target_labels).float().mean()
            acc_meter.update(acc.item())

        # progress bar and wandb logs per iteration (or you may prefer per-epoch)
        pbar.set_postfix(loss_current=loss.item(), loss_ravg=loss_meter.avg, accuracy=acc_meter.avg)

        if getattr(args, "use_wandb", False):
            log_dict = {
                "train/iter_loss": loss.item(),
                "train/mse_loss": (mse_loss.item() if isinstance(mse_loss, torch.Tensor) else float(mse_loss)),
                "train/ce_loss": (loss_ce.item() if isinstance(loss_ce, torch.Tensor) else float(loss_ce)),
                "train/lr": optimizer.param_groups[0]["lr"],
                "train/acc_iter": acc_meter.avg,
                "train/iter": (epoch * len(train_loader) + b_idx)
            }
            if pruning_sparsity is not None:
                log_dict["train/prune_sparsity"] = pruning_sparsity
            wandb.log(log_dict)

        # periodic evaluation and checkpointing
        if ((b_idx + 1) % args.eval_interval == 0) or (b_idx + 1 == len(train_loader)):
            model_copy.eval()

            acc = evaluate_new_mixed(val_loader, model_copy, -1, mp=args.mixed_precision)
            if acc > best_acc:
                best_acc = acc
                print(f"[Epoch {epoch+1}] New best accuracy: {best_acc:.4f}")

                encoder_states = {key: value.state_dict() for key, value in encoders.items()}
                decoder_states = {key: value.state_dict() for key, value in decoders.items()}

                all_state = {
                    'model_state_dict': model_copy.state_dict(),
                    'best_acc': best_acc,
                    'encoder_states': encoder_states,
                    'decoder_states': decoder_states,
                    'original_weights': original_weights,
                    'selected_layers': selected_layers,
                    'optimizer_state': optimizer.state_dict(),
                    'scaler_state': scaler.state_dict(),
                    'epoch': epoch + 1,
                    'rank': args.rank,
                }

                if scheduler is not None:
                    all_state['scheduler_state'] = scheduler.state_dict()

                if args.finetune_other_params and optimizer_finetune is not None:
                    all_state['optimizer_finetune_state'] = optimizer_finetune.state_dict()
                    if scheduler_finetune is not None:
                        all_state['scheduler_finetune_state'] = scheduler_finetune.state_dict()

                save_dir = f'saved_models/{args.base_dir}'
                # make sure directory exists
                import os
                os.makedirs(save_dir, exist_ok=True)

                torch.save(all_state, f'{save_dir}/{args.model_name}.pth')

            # update CSV metrics
            csv_metrics['epoch'].append(epoch + 1)
            csv_metrics['b_idx'].append(b_idx + 1)
            csv_metrics['val_acc'].append(acc)
            csv_metrics['best_acc'].append(best_acc)
            csv_metrics['train_loss'].append(loss_meter.avg)
            csv_metrics['train_acc'].append(acc_meter.avg)
            # optional: include pruning sparsity
            csv_metrics.setdefault('prune_sparsity', []).append(pruning_sparsity if pruning_sparsity is not None else 0.0)

            pd.DataFrame(csv_metrics).to_csv(f'saved_models/{args.base_dir}/{args.model_name}.csv', index=False)
            model_copy.train()

    return best_acc


def train(encoders,
          decoders,
          original_weights,
          original_model,
          model_copy,
          train_loader,
          val_loader,
          optimizer,
          scheduler,
          optimizer_finetune,
          scheduler_finetune,
          selected_layers,
          args):
    """
    Top-level training loop across epochs.
    """
    best_acc = 0.0
    csv_metrics = {'epoch': [], 'b_idx': [], 'val_acc': [], 'best_acc': [], 'train_loss': [], 'train_acc': []}
    scaler = GradScaler(enabled=args.mixed_precision)

    if scheduler is not None:
        csv_metrics['lr'] = [scheduler.get_last_lr()[0]]

    if args.finetune_other_params and (scheduler_finetune is not None):
        csv_metrics['lr_finetune'] = [scheduler_finetune.get_last_lr()[0]]

    # Optionally initialize W&B run if requested (make sure main.py hasn't already initialized)
    if getattr(args, "use_wandb", False):
        # If wandb already initialized (e.g., in main), this will just reuse the active run.
        if wandb.run is None:
            wandb.init(project=getattr(args, "wandb_project", "DeepCompress-ViT"),
                       entity=getattr(args, "wandb_entity", None),
                       config=vars(args))
        # name the run for clarity
        try:
            wandb.run.name = f"{args.model_name}_rank{args.rank}_prune{args.prune_threshold}"
        except Exception:
            pass

    for epoch in range(args.epochs):
        best_acc = train_one_epoch(
            epoch, encoders, decoders, original_model, model_copy, original_weights, train_loader,
            val_loader, optimizer, scheduler, scaler, args, csv_metrics, best_acc,
            optimizer_finetune=optimizer_finetune, scheduler_finetune=scheduler_finetune, selected_layers=selected_layers
        )

        if scheduler is not None:
            scheduler.step()
            csv_metrics['lr'].append(scheduler.get_last_lr()[0])

        if args.finetune_other_params and (scheduler_finetune is not None):
            scheduler_finetune.step()
            csv_metrics['lr_finetune'].append(scheduler_finetune.get_last_lr()[0])

    return best_acc
