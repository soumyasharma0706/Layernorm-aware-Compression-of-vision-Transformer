#!/usr/bin/env python3
"""
LayerNorm PTQ + KD finetuning script with encoded-params adaptation AND PRUNING.
- PTQ applied ONCE (before fine-tuning). LayerNorm params frozen.
- PRUNING applied to encoded parameters before KD.
- Pruned encoded weights remain FROZEN during KD fine-tuning.
- Device-safe, encoded-params adaptation, CSV logging (PTQ only) and a final PNG plot.
"""

import argparse
import csv
import os
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
from tqdm import tqdm

from src.models import get_models, get_encoder_decoders
from src.utils.data_utils import get_dataloaders_imagenet, get_dataloaders_cifar10
from src.utils.metrics import seed_everything
from src.utils.model_utils import process_model_blocks, update_model_weights, get_layer_names
from src.utils.model_utils import CustomFC


# ------------------ Utility: ensure model tensors are on a device ------------------
def move_model_to_device(model: nn.Module, device: torch.device):
    """Move all parameters/buffers and plain-tensor weight attributes to device."""
    device = torch.device(device)
    # Parameters
    for name, param in model.named_parameters(recurse=True):
        if param is None:
            continue
        try:
            param.data = param.data.to(device)
        except Exception:
            param.data = param.data.clone().detach().to(device)
    # Buffers
    for name, buf in model.named_buffers(recurse=True):
        if buf is None:
            continue
        try:
            buf.data = buf.data.to(device)
        except Exception:
            buf.data = buf.data.clone().detach().to(device)
    # Also move plain tensor attributes that are not nn.Parameter, e.g., CustomFC.weight
    for module in model.modules():
        for attr in ('weight', 'bias'):
            if hasattr(module, attr):
                val = getattr(module, attr)
                if isinstance(val, torch.Tensor) and not isinstance(val, nn.Parameter):
                    try:
                        setattr(module, attr, val.to(device))
                    except Exception:
                        setattr(module, attr, val.clone().detach().to(device))
    model.to(device)


# ------------------ Basic utilities: evaluation & quantization ------------------
def quick_evaluate(model, val_loader, device, mp=False, desc='Evaluating'):
    """Evaluate model accuracy (ensures model on device)."""
    device = torch.device(device)
    model.to(device)
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for images, labels in tqdm(val_loader, desc=desc, leave=False):
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            with torch.cuda.amp.autocast(enabled=mp):
                outputs = model(images)
                if isinstance(outputs, dict):
                    outputs = outputs.get('head', outputs)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
    acc = 100. * correct / total if total > 0 else 0.0
    print(f"{desc} - Accuracy: {acc:.2f}%")
    return acc


def quantize_tensor_channelwise(tensor, nbits=8):
    """Channel-wise min-max quantization -> dequantize output (simulated PTQ)."""
    if tensor is None or tensor.numel() == 0:
        return tensor

    if tensor.ndim == 1:
        t_min = tensor.min()
        t_max = tensor.max()
        qmin = 0
        qmax = 2 ** nbits - 1
        scale = (t_max - t_min) / qmax
        scale = torch.clamp(scale, min=1e-8)
        zero_point = qmin - t_min / scale
        zero_point = torch.clamp(zero_point, qmin, qmax).round()
        tensor_q = torch.clamp((tensor / scale + zero_point).round(), qmin, qmax)
        tensor_dq = (tensor_q - zero_point) * scale
        return tensor_dq

    dims_to_reduce = tuple(range(tensor.ndim - 1))
    t_min = tensor.min(dim=dims_to_reduce[0], keepdim=True)[0]
    t_max = tensor.max(dim=dims_to_reduce[0], keepdim=True)[0]
    for dim in dims_to_reduce[1:]:
        t_min = t_min.min(dim=dim, keepdim=True)[0]
        t_max = t_max.max(dim=dim, keepdim=True)[0]

    qmin = 0
    qmax = 2 ** nbits - 1
    scale = (t_max - t_min) / qmax
    scale = torch.clamp(scale, min=1e-8)
    zero_point = qmin - t_min / scale
    zero_point = torch.clamp(zero_point, qmin, qmax).round()

    tensor_q = torch.clamp((tensor / scale + zero_point).round(), qmin, qmax)
    tensor_dq = (tensor_q - zero_point) * scale
    return tensor_dq


def quantize_layernorm_weights_inplace(model: nn.Module, nbits=8, backup_dict=None, device=None):
    """
    Quantize LayerNorm weight & bias channel-wise and replace their .data in-place
    with the quantize->dequantized values (simulated PTQ).
    If backup_dict is provided (dict), store original FP32 tensors there keyed by module path + '.weight' / '.bias'
    device: optional device to put quantized tensors on (if None, use model device).
    """
    ln_count = 0
    if device is None:
        try:
            device = next(model.parameters()).device
        except StopIteration:
            device = torch.device('cpu')
    device = torch.device(device)

    for name, module in model.named_modules():
        if isinstance(module, torch.nn.LayerNorm):
            if backup_dict is not None:
                if module.weight is not None:
                    backup_dict[f"{name}.weight"] = module.weight.data.clone().detach().cpu()
                if module.bias is not None:
                    backup_dict[f"{name}.bias"] = module.bias.data.clone().detach().cpu()

            with torch.no_grad():
                if module.weight is not None:
                    qdq = quantize_tensor_channelwise(module.weight.data, nbits=nbits)
                    module.weight.data = qdq.detach().to(device)
                if module.bias is not None:
                    qdq_b = quantize_tensor_channelwise(module.bias.data, nbits=nbits)
                    module.bias.data = qdq_b.detach().to(device)
            ln_count += 1
    # ensure entire model on device after changes
    move_model_to_device(model, device)
    return ln_count


# ------------------ CustomFC detach helper ------------------
def detach_custom_fc_weights(model, device="cuda"):
    """
    Detach CustomFC weights so they don't keep graph history,
    and ensure they stay as nn.Parameter with .data replaced only.
    """
    for name, module in model.named_modules():
        if isinstance(module, CustomFC):
            module.weight.data = module.weight.data.detach().to(device)
            if module.bias is not None:
                module.bias.data = module.bias.data.detach().to(device)
    print("✓ CustomFC weights successfully detached and moved to device")


# ================== PRUNING FUNCTIONS ==================

def magnitude_prune_encoded_params(student_model: nn.Module, prune_ratio: float = 0.3, device: torch.device = None):
    """
    Apply magnitude-based pruning to encoded parameters.
    Args:
        student_model: Model containing encoded_params (nn.ParameterDict)
        prune_ratio: Fraction of smallest-magnitude weights to prune (0.0 to 1.0)
        device: Device to perform operations on
    Returns:
        prune_mask_dict: Dictionary mapping parameter keys to binary masks (1 = keep, 0 = pruned)
    """
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    device = torch.device(device)
    
    if not hasattr(student_model, 'encoded_params') or len(student_model.encoded_params) == 0:
        print("Warning: No encoded_params found. Skipping pruning.")
        return {}
    
    prune_mask_dict = {}
    total_params = 0
    pruned_params = 0
    
    print(f"\n{'='*60}")
    print(f"PRUNING ENCODED PARAMETERS (Ratio: {prune_ratio:.2%})")
    print(f"{'='*60}")
    
    for key, param in student_model.encoded_params.items():
        param_data = param.data.to(device)
        total_params += param_data.numel()
        
        # Compute magnitude-based threshold
        abs_values = param_data.abs().flatten()
        k = int(prune_ratio * abs_values.numel())
        
        if k > 0:
            threshold = torch.kthvalue(abs_values, k).values
            mask = (param_data.abs() >= threshold).float().to(device)
        else:
            mask = torch.ones_like(param_data, device=device)
        
        # Apply mask to zero out pruned weights
        with torch.no_grad():
            param.data = param_data * mask
        
        prune_mask_dict[key] = mask
        
        num_pruned = (mask == 0).sum().item()
        pruned_params += num_pruned
        
        print(f"  {key}: Pruned {num_pruned}/{param_data.numel()} "
              f"({100*num_pruned/param_data.numel():.2f}%) weights")
    
    overall_prune_pct = 100 * pruned_params / total_params if total_params > 0 else 0.0
    print(f"\nTotal: Pruned {pruned_params}/{total_params} ({overall_prune_pct:.2f}%) weights")
    print(f"{'='*60}\n")
    
    return prune_mask_dict


def apply_prune_masks(student_model: nn.Module, prune_mask_dict: dict, device: torch.device):
    """
    Apply pruning masks to encoded parameters (set pruned weights to zero).
    This ensures pruned weights stay frozen during training.
    """
    if not hasattr(student_model, 'encoded_params') or len(prune_mask_dict) == 0:
        return
    
    device = torch.device(device)
    for key, mask in prune_mask_dict.items():
        if key in student_model.encoded_params:
            with torch.no_grad():
                student_model.encoded_params[key].data *= mask.to(device)


def create_pruning_hook(mask: torch.Tensor, device: torch.device):
    """
    Create a backward hook that zeros out gradients for pruned weights.
    This effectively freezes pruned weights during training.
    """
    device = torch.device(device)
    mask = mask.to(device)
    
    def hook(grad):
        if grad is not None:
            return grad * mask
        return grad
    
    return hook


def register_pruning_hooks(student_model: nn.Module, prune_mask_dict: dict, device: torch.device):
    """
    Register backward hooks on encoded parameters to zero gradients of pruned weights.
    This keeps pruned weights frozen during training.
    Returns:
        List of hook handles (to remove later if needed)
    """
    if not hasattr(student_model, 'encoded_params'):
        return []
    
    device = torch.device(device)
    hook_handles = []
    
    for key, param in student_model.encoded_params.items():
        if key in prune_mask_dict:
            mask = prune_mask_dict[key].to(device)
            handle = param.register_hook(create_pruning_hook(mask, device))
            hook_handles.append(handle)
            print(f"  Registered pruning hook for: {key}")
    
    return hook_handles


# ================== END PRUNING FUNCTIONS ==================


# ------------------ Encoded params helpers ------------------
def create_encoded_parameters(student_model: nn.Module, encoders: dict, original_weights: dict, device: torch.device):
    """
    Compute initial encoded vectors via encoders(original_weights)
    and register them as trainable parameters in student_model.encoded_params (nn.ParameterDict) on device.
    """
    device = torch.device(device)
    encoded_dict = {}
    for key, enc in encoders.items():
        if key in original_weights:
            enc = enc.to(device)
            with torch.no_grad():
                encoded = enc(original_weights[key].to(device))
                encoded_param = nn.Parameter(encoded.detach().clone().to(device))
                encoded_dict[key] = encoded_param
    if len(encoded_dict) > 0:
        student_model.encoded_params = nn.ParameterDict({k: v for k, v in encoded_dict.items()})
    else:
        student_model.encoded_params = nn.ParameterDict()
    move_model_to_device(student_model, device)
    return student_model.encoded_params


def decode_from_encoded_params(student_model: nn.Module, decoders: dict, device: torch.device):
    """
    Run decoders on student_model.encoded_params to produce decoded_weights dict (CPU tensors)
    suitable to pass into update_model_weights (which expects CPU tensors).
    """
    decoded = {}
    device = torch.device(device)
    for key, encoded_param in student_model.encoded_params.items():
        if key in decoders:
            dec = decoders[key].to(device)
            with torch.no_grad():
                decoded_w = dec(encoded_param.to(device))
                decoded[key] = decoded_w.detach().cpu()
    return decoded


def auxiliary_update_encoded_params(student_model: nn.Module, decoders: dict, target_decoded_dict: dict,
                                    device: torch.device, encoded_lr=1e-4, aux_steps=2,
                                    prune_mask_dict=None):
    """
    Perform a few steps of auxiliary optimization to update encoded_params so that
    decoders(encoded_param) approximate target_decoded_dict.
    If prune_mask_dict is provided, apply masks after each update to keep pruned weights at zero.
    """
    device = torch.device(device)
    if not hasattr(student_model, 'encoded_params') or len(student_model.encoded_params) == 0:
        return
    encoded_params = [p for p in student_model.encoded_params.parameters()]
    opt = torch.optim.AdamW(encoded_params, lr=encoded_lr, weight_decay=0)
    for step in range(aux_steps):
        opt.zero_grad()
        total_loss = None
        count = 0
        for key, enc_param in student_model.encoded_params.items():
            if key not in decoders or key not in target_decoded_dict:
                continue
            dec = decoders[key].to(device)
            decoded_pred = dec(enc_param.to(device))
            target = target_decoded_dict[key].to(device)
            loss = F.mse_loss(decoded_pred, target)
            total_loss = loss if total_loss is None else (total_loss + loss)
            count += 1
        if count == 0:
            break
        total_loss = total_loss / float(count)
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(encoded_params, max_norm=1.0)
        opt.step()
        
        # Apply pruning masks after optimizer step to keep pruned weights at zero
        if prune_mask_dict is not None:
            apply_prune_masks(student_model, prune_mask_dict, device)
    
    move_model_to_device(student_model, device)


# ------------------ Patch CustomFC weights if decoded tensors are provided ------------------
def patch_custom_fc_weights(compressed_model: nn.Module, decoded_weights: dict, args, device=None):
    """
    If CustomFC weight attributes are missing, set them from decoded_weights.
    After assignment, move those attributes to `device`.
    """
    if device is None:
        try:
            device = next(compressed_model.parameters()).device
        except StopIteration:
            device = torch.device('cpu')
    device = torch.device(device)

    for i in range(args.total_blocks):
        # attn.qkv
        if hasattr(compressed_model.blocks[i].attn, 'qkv') and getattr(compressed_model.blocks[i].attn.qkv, "weight", None) is None:
            if "qkv" in decoded_weights:
                qkv_matrices = torch.split(decoded_weights["qkv"].detach(), args.hidden_dim, dim=0)
                w = qkv_matrices[i].T.contiguous().detach()
                compressed_model.blocks[i].attn.qkv.weight = w
                compressed_model.blocks[i].attn.qkv.weight = compressed_model.blocks[i].attn.qkv.weight.to(device)
        # attn.proj
        if hasattr(compressed_model.blocks[i].attn, 'proj') and getattr(compressed_model.blocks[i].attn.proj, "weight", None) is None:
            if "proj" in decoded_weights:
                proj_matrices = torch.split(decoded_weights["proj"].detach(), args.hidden_dim, dim=0)
                w = proj_matrices[i].T.contiguous().detach()
                compressed_model.blocks[i].attn.proj.weight = w
                compressed_model.blocks[i].attn.proj.weight = compressed_model.blocks[i].attn.proj.weight.to(device)
        # mlp.fc1
        if hasattr(compressed_model.blocks[i].mlp, 'fc1') and getattr(compressed_model.blocks[i].mlp.fc1, "weight", None) is None:
            if "fc1" in decoded_weights:
                fc1_matrices = torch.split(decoded_weights["fc1"].detach(), args.hidden_dim, dim=0)
                w = fc1_matrices[i].T.contiguous().detach()
                compressed_model.blocks[i].mlp.fc1.weight = w
                compressed_model.blocks[i].mlp.fc1.weight = compressed_model.blocks[i].mlp.fc1.weight.to(device)
        # mlp.fc2
        if hasattr(compressed_model.blocks[i].mlp, 'fc2') and getattr(compressed_model.blocks[i].mlp.fc2, "weight", None) is None:
            if "fc2" in decoded_weights:
                fc2_matrices = torch.split(decoded_weights["fc2"].detach(), args.hidden_dim * 4, dim=0)
                w = fc2_matrices[i].T.contiguous().detach()
                compressed_model.blocks[i].mlp.fc2.weight = w
                compressed_model.blocks[i].mlp.fc2.weight = compressed_model.blocks[i].mlp.fc2.weight.to(device)

    move_model_to_device(compressed_model, device)


# ------------------ Main finetuning (KD) with LN PTQ, encoded adaptation AND PRUNING ------------------
def finetune_with_kd(
    student, teacher, encoders, decoders, original_weights_dict, train_loader, val_loader, device, args,
    epochs=5, lr=1e-5, mp=False, max_batches=None,
    temperature=4.0, ce_weight=1.0, kd_weight=0.5,
    nbits=8, requantize_ln_every_epoch=False, restore_ln_fp32_after_kd=False,
    encoded_lr=1e-4, encoded_aux_steps=2,
    prune_ratio=0.0, apply_pruning=False
):
    """
    Train non-LN parameters with KD while LayerNorm params are PTQ'ed once before KD.
    Also update encoded params via auxiliary MSE steps so decoders(encoded) follow targets.
    NEW: Apply pruning to encoded parameters and keep pruned weights frozen during training.
    CSV logger (ptq only) and produce a PTQ-accuracy PNG at the end.
    """
    device = torch.device(device)
    student.to(device)
    teacher.to(device)
    teacher.eval()
    for param in teacher.parameters():
        param.requires_grad = False

    # Freeze LayerNorm params; allow others to train
    for module in student.modules():
        if isinstance(module, nn.LayerNorm):
            if module.weight is not None:
                module.weight.requires_grad = False
            if module.bias is not None:
                module.bias.requires_grad = False

    # Detach/move custom FC weights and buffers to device
    detach_custom_fc_weights(student, device=device)

    # Create encoded params if not already present
    if not hasattr(student, 'encoded_params') or len(student.encoded_params) == 0:
        create_encoded_parameters(student, encoders, original_weights_dict, device)

    # ========== PRUNING SECTION ==========
    prune_mask_dict = {}
    pruning_hooks = []
    
    if apply_pruning and prune_ratio > 0.0:
        # Apply magnitude-based pruning to encoded parameters
        prune_mask_dict = magnitude_prune_encoded_params(student, prune_ratio=prune_ratio, device=device)
        
        # Register hooks to zero gradients of pruned weights (keeps them frozen)
        print("\nRegistering pruning hooks to freeze pruned weights:")
        pruning_hooks = register_pruning_hooks(student, prune_mask_dict, device)
        print(f"✓ {len(pruning_hooks)} pruning hooks registered\n")
        
        # Apply masks immediately after pruning
        apply_prune_masks(student, prune_mask_dict, device)
    # ========== END PRUNING SECTION ==========

    # Decode encoded params and write into model (decoded dict in CPU for update_model_weights)
    decoded_w = decode_from_encoded_params(student, decoders, device)
    update_model_weights(student, decoded_w, args.total_blocks, get_layer_names(args), args.skip_qkv, args.hidden_dim)
    patch_custom_fc_weights(student, decoded_w, args, device=device)
    move_model_to_device(student, device)

    # Prepare trainable parameters (everything except frozen LN params)
    trainable_params = [p for n, p in student.named_parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs), eta_min=1e-6)
    scaler = torch.cuda.amp.GradScaler(enabled=mp)

    # Prepare teacher-decoded targets used by the auxiliary encoded optimizer
    teacher_decoded_targets = {}
    for key, enc in encoders.items():
        if key in original_weights_dict and key in decoders:
            enc = enc.to(device)
            dec = decoders[key].to(device)
            with torch.no_grad():
                encoded_init = enc(original_weights_dict[key].to(device))
                decoded_target = dec(encoded_init).detach().cpu()
                teacher_decoded_targets[key] = decoded_target

    # Backup LN FP32 if requested
    ln_fp32_backup = {} if restore_ln_fp32_after_kd else None

    # CSV logger initialization (PTQ-only minimal)
    if apply_pruning and prune_ratio > 0.0:
        csv_path = f"ptq_log_{nbits}bit_pruned_{int(prune_ratio*100)}pct.csv"
    else:
        csv_path = f"ptq_log_{nbits}bit_no_pruning.csv"
    csv_header_needed = not os.path.exists(csv_path)
    csv_file = open(csv_path, "a", newline="")
    csv_writer = csv.writer(csv_file)
    if csv_header_needed:
        csv_writer.writerow(["epoch", "ptq_acc"])

    # list to track PTQ accuracy history for plotting
    ptq_acc_history = []

    # Apply initial LN PTQ once (before KD) and evaluate once
    num_ln = quantize_layernorm_weights_inplace(student, nbits=nbits, backup_dict=ln_fp32_backup, device=device)
    print(f"Applied initial LayerNorm PTQ to {num_ln} LayerNorm layers (nbits={nbits})")
    ptq_before = quick_evaluate(student, val_loader, device, mp, desc="After PTQ+Pruning (before KD)")
    print(f"PTQ+Pruning Accuracy before KD: {ptq_before:.2f}%\n")

    best_ptq_acc = ptq_before
    best_val_acc = 0.0

    # MAIN KD loop (no re-quantization each epoch)
    start_time = time.time()
    for epoch in range(epochs):
        epoch_start = time.time()
        student.train()
        epoch_loss = 0.0
        epoch_ce = 0.0
        epoch_kd = 0.0
        correct = 0
        total = 0
        num_batches = 0

        pbar = tqdm(train_loader, desc=f'KD Epoch {epoch+1}/{epochs}')
        for batch_idx, (img, target) in enumerate(pbar):
            if max_batches is not None and batch_idx >= max_batches:
                break

            img = img.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)

            optimizer.zero_grad()

            student_out = student(img)

            with torch.no_grad():
                teacher_out = teacher(img).detach()

            ce_loss = F.cross_entropy(student_out, target)
            kd_loss = F.kl_div(
                F.log_softmax(student_out / temperature, dim=1),
                F.softmax(teacher_out.detach() / temperature, dim=1),
                reduction='batchmean'
            ) * (temperature * temperature)

            total_loss = ce_weight * ce_loss + kd_weight * kd_loss

            if torch.isnan(total_loss):
                print("WARNING: NaN loss detected. Skipping batch.")
                continue

            if mp:
                scaler.scale(total_loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
                optimizer.step()

            # Apply pruning masks after optimizer step (if pruning is enabled)
            if apply_pruning and len(prune_mask_dict) > 0:
                apply_prune_masks(student, prune_mask_dict, device)

            student_out = student_out.detach()
            epoch_loss += total_loss.item()
            epoch_ce += ce_loss.item()
            epoch_kd += kd_loss.item()
            num_batches += 1

            _, preds = torch.max(student_out, 1)
            correct += (preds == target).sum().item()
            total += target.size(0)
            train_acc = 100.0 * correct / total if total > 0 else 0.0

            pbar.set_postfix(loss=total_loss.item(), CE=ce_loss.item(), KD=kd_loss.item(), acc=train_acc)

        scheduler.step()
        current_lr = optimizer.param_groups[0]['lr']

        # Validate (model currently with PTQ-applied LayerNorms from before KD)
        val_acc = quick_evaluate(student, val_loader, device, mp, desc=f'Val Epoch {epoch+1}')
        train_acc = 100.0 * correct / total if total > 0 else 0.0

        # Auxiliary encoded updates: update student.encoded_params to match teacher_decoded_targets
        if hasattr(student, 'encoded_params') and len(student.encoded_params) > 0:
            auxiliary_update_encoded_params(student, decoders, teacher_decoded_targets, device,
                                            encoded_lr=encoded_lr, aux_steps=encoded_aux_steps,
                                            prune_mask_dict=prune_mask_dict if apply_pruning else None)
            # decode updated encoded params and write into model for next epoch
            decoded_w = decode_from_encoded_params(student, decoders, device)
            update_model_weights(student, decoded_w, args.total_blocks, get_layer_names(args), args.skip_qkv, args.hidden_dim)
            patch_custom_fc_weights(student, decoded_w, args, device=device)
            move_model_to_device(student, device)

        # Evaluate PTQ accuracy (the model still uses the single PTQ-applied LayerNorms)
        ptq_val_acc = quick_evaluate(student, val_loader, device, mp, desc=f'Val PTQ After Epoch {epoch+1}')

        # Append and log PTQ accuracy
        ptq_acc_history.append(ptq_val_acc)
        csv_writer.writerow([epoch + 1, round(ptq_val_acc, 4)])
        csv_file.flush()

        avg_loss = epoch_loss / num_batches if num_batches > 0 else 0.0
        avg_ce = epoch_ce / num_batches if num_batches > 0 else 0.0
        avg_kd = epoch_kd / num_batches if num_batches > 0 else 0.0

        print(f"Epoch {epoch+1}/{epochs}")
        print(f"  LR: {current_lr:.2e}")
        print(f"  Train Loss: {avg_loss:.4f} (CE: {avg_ce:.4f}, KD: {avg_kd:.4f})")
        print(f"  Train Acc: {train_acc:.2f}%, Val Acc: {val_acc:.2f}%")
        print(f"  PTQ Val Acc (after epoch): {ptq_val_acc:.2f}%")

        if ptq_val_acc > best_ptq_acc:
            best_ptq_acc = ptq_val_acc
            print("  ✓ New best PTQ validation accuracy.")
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            print("  ✓ New best FP32 validation accuracy (model currently with PTQ LN).")

        epoch_time = time.time() - epoch_start
        print(f"  Epoch time: {epoch_time:.1f}s")

    total_time = time.time() - start_time
    print(f"Total KD time: {total_time:.1f}s")

    # Remove pruning hooks
    if len(pruning_hooks) > 0:
        for handle in pruning_hooks:
            handle.remove()
        print(f"\n✓ Removed {len(pruning_hooks)} pruning hooks")

    # optionally restore LN fp32
    if restore_ln_fp32_after_kd and ln_fp32_backup:
        restored = 0
        for name, module in student.named_modules():
            if isinstance(module, torch.nn.LayerNorm):
                w_key = f"{name}.weight"
                b_key = f"{name}.bias"
                with torch.no_grad():
                    if module.weight is not None and w_key in ln_fp32_backup:
                        module.weight.data = ln_fp32_backup[w_key].to(device)
                        restored += 1
                    if module.bias is not None and b_key in ln_fp32_backup:
                        module.bias.data = ln_fp32_backup[b_key].to(device)
        print(f"Restored {restored} LayerNorm parameters from FP32 backup after KD.")

    # Close CSV file
    csv_file.close()

    # Generate and save PTQ accuracy plot (one PNG for all epochs)
    if len(ptq_acc_history) > 0:
        plt.figure()
        epochs_x = list(range(1, len(ptq_acc_history) + 1))
        plt.plot(epochs_x, ptq_acc_history, marker='o')
        plt.xlabel("Epoch")
        plt.ylabel("PTQ Accuracy (%)")
        if apply_pruning and prune_ratio > 0.0:
            plt.title(f"PTQ Accuracy Across Epochs ({nbits}-bit, Prune: {prune_ratio:.1%})")
            png_path = f"ptq_accuracy_{nbits}bit_pruned_{int(prune_ratio*100)}pct.png"
        else:
            plt.title(f"PTQ Accuracy Across Epochs ({nbits}-bit, No Pruning)")
            png_path = f"ptq_accuracy_{nbits}bit_no_pruning.png"
        plt.grid(True)
        plt.savefig(png_path, bbox_inches='tight', dpi=200)
        plt.close()
        print(f"Saved PTQ accuracy plot to {png_path}")

    return best_ptq_acc, best_val_acc


# ------------------ main ------------------
def main(args):
    seed_everything()
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    args.hidden_dim = getattr(args, 'hidden_dim', (768 if 'base' in args.model_name else 384))
    args.rank = getattr(args, 'rank', args.rank if hasattr(args, 'rank') else 64)

    print("=" * 80)
    print("LAYERNORM PTQ + KD + ENCODED PARAMS ADAPTATION + PRUNING (DEVICE-FIXED)")
    print("=" * 80)

    print("\n[1/8] Loading checkpoint...")
    state = torch.load(args.state_path, map_location=device)

    print("[2/8] Initializing teacher and student models...")
    teacher_model, student_model = get_models(args)
    move_model_to_device(teacher_model, device)
    move_model_to_device(student_model, device)

    print("[3/8] Processing model blocks for student model...")
    selected_layers = get_layer_names(args)
    original_weights, input_seq_lens = process_model_blocks(
        teacher_model, student_model, args, selected_layers=selected_layers, skip_qkv=args.skip_qkv
    )

    print("[4/8] Building encoders/decoders and loading states if present...")
    encoders, decoders = get_encoder_decoders(selected_layers, input_seq_lens, args)
    for key in encoders.keys():
        if key in state.get('encoder_states', {}):
            encoders[key].load_state_dict(state['encoder_states'][key])
            decoders[key].load_state_dict(state['decoder_states'][key])

    # compute initial decoded weights using encoders/decoders and update model
    decoded_weights_init = {}
    for key in decoders.keys():
        if key in encoders and key in original_weights:
            enc = encoders[key].to(device)
            dec = decoders[key].to(device)
            with torch.no_grad():
                encoded = enc(original_weights[key].to(device))
                decoded = dec(encoded)
                decoded_weights_init[key] = decoded.detach().cpu()

    update_model_weights(student_model, decoded_weights_init, args.total_blocks, selected_layers, args.skip_qkv, args.hidden_dim)
    patch_custom_fc_weights(student_model, decoded_weights_init, args, device=device)

    if 'model_state_dict' in state:
        student_model.load_state_dict(state['model_state_dict'], strict=False)
    move_model_to_device(student_model, device)

    print("\nDetaching CustomFC weights to break computational graphs...")
    detach_custom_fc_weights(student_model, device=device)

    print("\n[5/8] Preparing dataloaders...")
    if args.dataset == 'imagenet':
        train_loader, val_loader = get_dataloaders_imagenet(args.batch_size)
    else:
        train_loader, val_loader, _ = get_dataloaders_cifar10(args.batch_size)

    print("[6/8] Creating encoded parameters on student model (trainable)...")
    create_encoded_parameters(student_model, encoders, original_weights, device)

    print("[7/8] Starting KD finetuning with LayerNorm PTQ + Pruning (applied once) and encoded params adaptation...")
    best_ptq, best_val = finetune_with_kd(
        student=student_model,
        teacher=teacher_model,
        encoders=encoders,
        decoders=decoders,
        original_weights_dict=original_weights,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        args=args,
        epochs=args.kd_epochs,
        lr=args.kd_lr,
        mp=args.mixed_precision,
        max_batches=args.max_batches_per_epoch,
        temperature=args.temperature,
        ce_weight=args.ce_weight,
        kd_weight=args.kd_weight,
        nbits=args.nbits,
        requantize_ln_every_epoch=False,  # <-- PTQ only once (before KD)
        restore_ln_fp32_after_kd=args.restore_ln_fp32,
        encoded_lr=args.encoded_lr,
        encoded_aux_steps=args.encoded_aux_steps,
        prune_ratio=args.prune_ratio,
        apply_pruning=args.apply_pruning
    )

    print("[8/8] Final evaluation...")
    final_eval = quick_evaluate(student_model, val_loader, device, args.mixed_precision, desc="Final After KD+Pruning")

    print("\n" + "=" * 80)
    print("RESULTS SUMMARY")
    print("=" * 80)
    print(f"Pruning Ratio Applied:                         {args.prune_ratio:.2%}")
    print(f"Best PTQ Validation Accuracy seen during KD:   {best_ptq:.2f}%")
    print(f"Best (FP32-view) Validation Accuracy seen:     {best_val:.2f}%")
    print(f"Final Validation Accuracy (current model state): {final_eval:.2f}%")
    print("=" * 80)

    suffix = f"_ln_ptq_{args.nbits}bit"
    if args.apply_pruning:
        suffix += f"_pruned_{int(args.prune_ratio*100)}pct"
    if args.kd_epochs > 0:
        suffix += f"_kd{args.kd_epochs}e_T{args.temperature}"
    out_path = os.path.splitext(args.state_path)[0] + suffix + ".pth"

    torch.save({'model_state_dict': student_model.state_dict()}, out_path)
    print(f'\n✓ Quantized+pruned+adapted model saved to {out_path}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='LayerNorm PTQ + KD + Pruning + Encoded params adaptation (device-safe)')
    parser.add_argument('--state_path', type=str, required=True)
    parser.add_argument('--model_name', type=str, default='deit_small_patch16_224')
    parser.add_argument('--dataset', type=str, default='imagenet', choices=['imagenet', 'cifar10'])
    parser.add_argument('--batch_size', type=int, default=256)
    parser.add_argument('--device', type=str, default='cuda:0')
    parser.add_argument('--mixed_precision', action='store_true')
    parser.add_argument('--nbits', type=int, default=8)
    parser.add_argument('--skip_qkv', action='store_true', default=False)
    parser.add_argument('--total_blocks', type=int, default=12)
    parser.add_argument('--rank', type=int, default=64)
    parser.add_argument('--hidden_dim', type=int, default=384)

    # KD args
    parser.add_argument('--kd_epochs', type=int, default=5, help='Number of KD epochs (0 = no KD)')
    parser.add_argument('--kd_lr', type=float, default=1e-5, help='Learning rate for KD')
    parser.add_argument('--temperature', type=float, default=4.0, help='Temperature for KD softmax')
    parser.add_argument('--ce_weight', type=float, default=1.0, help='Weight for cross-entropy loss')
    parser.add_argument('--kd_weight', type=float, default=0.5, help='Weight for KD loss')
    parser.add_argument('--max_batches_per_epoch', type=int, default=None)

    # LN PTQ behavior
    parser.add_argument('--restore_ln_fp32', action='store_true',
                        help='If set, restore original FP32 LayerNorm params after KD (uses small extra memory for backup).')

    # encoded params aux training
    parser.add_argument('--encoded_lr', type=float, default=1e-4, help='LR for encoded param auxiliary updates')
    parser.add_argument('--encoded_aux_steps', type=int, default=2, help='Aux steps per epoch to update encoded params')

    # NEW: Pruning arguments
    parser.add_argument('--apply_pruning', action='store_true', 
                        help='Enable pruning on encoded parameters')
    parser.add_argument('--prune_ratio', type=float, default=0.3,
                        help='Fraction of weights to prune (0.0 to 1.0). Default: 0.3 (30%%)')

    args = parser.parse_args()
    main(args)