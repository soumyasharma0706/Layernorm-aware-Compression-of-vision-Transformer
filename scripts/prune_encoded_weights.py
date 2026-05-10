#!/usr/bin/env python3
"""
prune_encoded_weights.py

Script to prune the encoded weights (output of encoders), decoder weights,
and first/last layers (patch_embed/head) of a compressed ViT model.
This script allows different sparsity levels for:
1. Encoded weights (encoder outputs)
2. Decoder weights
3. Patch embedding layer
4. Head/classifier layer

Example usage:
  python scripts/prune_encoded_weights.py \
    --state_path saved_models/small_rank_277/deit_small_patch16_224.pth \
    --model_name deit_small_patch16_224 \
    --encoded_sparsity 0.01 \
    --decoder_sparsity 0.01 \
    --patch_embed_sparsity 0.1 \
    --head_sparsity 0.1 \
    --steps 2 \
    --finetune_epochs 1
"""
import argparse
import os
import sys
import torch
import torch.nn as nn
import torch.nn.utils.prune as prune
import torch.optim as optim
from tqdm import tqdm
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import numpy as np

# repo imports
repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)

from src.models import get_models, get_encoder_decoders
from src.utils.model_utils import process_model_blocks, update_model_weights, get_layer_names
from src.utils.data_utils import get_dataloaders_imagenet
from src.utils.metrics import seed_everything, evaluate_new_mixed


def change_to_half(model):
    """Convert specific model parameters to half precision."""
    for module in model.modules():
        if isinstance(module, nn.LayerNorm):
            if module.weight is not None:
                module.weight.data = module.weight.data.half()
            if module.bias is not None:
                module.bias.data = module.bias.data.half()

    if hasattr(model, 'pos_embed'):
        model.pos_embed.data = model.pos_embed.data.half()
    if hasattr(model, 'cls_token'):
        model.cls_token.data = model.cls_token.data.half()

    for name, param in model.named_parameters():
        if 'bias' in name and param is not None:
            param.data = param.data.half()


def apply_pruning_to_tensor(tensor, amount):
    """Apply L1 unstructured pruning to a tensor."""
    with torch.no_grad():
        # Calculate L1 norm for each element
        l1_norm = torch.abs(tensor)
        
        # Calculate threshold for pruning
        k = int(amount * tensor.numel())
        if k == 0:
            return tensor
        
        # Get the k-th smallest value as threshold
        threshold = torch.kthvalue(l1_norm.view(-1), k).values
        
        # Create mask and apply it
        mask = l1_norm > threshold
        pruned_tensor = tensor * mask
        
        return pruned_tensor


def collect_prunable_parameters(model, skip_norms=True):
    """Collect prunable parameters from the model."""
    params = []
    for name, module in model.named_modules():
        # Skip normalization layers
        if skip_norms and ('norm' in name.lower() or isinstance(module, nn.LayerNorm)):
            continue
        if hasattr(module, 'weight') and isinstance(getattr(module, 'weight'), nn.Parameter):
            params.append((module, 'weight'))
    return params


def print_sparsity(tensor_or_model, name=''):
    """Print sparsity of a tensor or model parameters."""
    if isinstance(tensor_or_model, torch.Tensor):
        total = tensor_or_model.numel()
        zeros = (tensor_or_model == 0).sum().item()
        print(f"Sparsity {name}: {zeros}/{total} ({100.0 * zeros/total:.2f}%)")
    else:
        # For modules, check if it has a weight attribute directly
        if hasattr(tensor_or_model, 'weight') and tensor_or_model.weight is not None:
            weight = tensor_or_model.weight
            # Handle pruned weights: PyTorch pruning uses masks, so we check the actual weight value
            total = weight.numel()
            # Use a small threshold for floating point comparison
            zeros = (torch.abs(weight) < 1e-8).sum().item()
            print(f"Sparsity {name}: {zeros}/{total} ({100.0 * zeros/total:.2f}%)")
        else:
            # Fallback: iterate through named_parameters
            total = 0
            zeros = 0
            for param_name, p in tensor_or_model.named_parameters():
                if p.numel() == 0:
                    continue
                if 'weight' in param_name:
                    total += p.numel()
                    zeros += int((torch.abs(p) < 1e-8).sum().item())
            print(f"Model Sparsity {name}: {zeros}/{total} ({100.0 * zeros/total:.2f}%)")


def finetune_model(model, train_loader, val_loader, device, epochs=1, lr=1e-4, wd=1e-4, 
                   teacher=None, mp=False, ce_weight=1.0, kd_weight=0.5, temperature=4.0):
    """
    Finetune model after pruning with combined losses:
    1. Cross-entropy loss between model outputs and ground truth labels
    2. Knowledge distillation loss between teacher and student model outputs
    
    Args:
        model: Student model (pruned model) to finetune
        teacher: Teacher model (original uncompressed model) for knowledge distillation
        ce_weight: Weight for cross-entropy loss (default: 1.0)
        kd_weight: Weight for knowledge distillation loss (default: 0.5)
        temperature: Temperature for knowledge distillation (default: 4.0)
    """
    model.to(device)
    if teacher is not None:
        teacher.to(device)
        teacher.eval()  # Teacher should be in eval mode
    
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs), eta_min=1e-6)
    scaler = torch.cuda.amp.GradScaler(enabled=mp)
    
    epoch_accs = []
    epoch_losses = []
    epoch_ce_losses = []
    epoch_kd_losses = []

    for epoch in range(epochs):
        model.train()
        epoch_loss = 0.0
        epoch_ce_loss = 0.0
        epoch_kd_loss = 0.0
        num_batches = 0
        pbar = tqdm(train_loader, desc=f'Finetune epoch {epoch+1}/{epochs}')
        
        for imgs, targets in pbar:
            imgs = imgs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            optimizer.zero_grad()
            with torch.cuda.amp.autocast(enabled=mp):
                # Student model forward pass
                student_outputs = model(imgs)
                
                # 1. Cross-entropy loss with ground truth labels
                ce_loss = nn.functional.cross_entropy(student_outputs, targets)
                
                # 2. Knowledge distillation loss (if teacher provided)
                kd_loss = 0.0
                if teacher is not None:
                    with torch.no_grad():
                        teacher_outputs = teacher(imgs)
                    
                    # KL divergence between student and teacher softmax distributions
                    # Using temperature scaling for softer probability distributions
                    kd_loss = nn.functional.kl_div(
                        nn.functional.log_softmax(student_outputs / temperature, dim=1),
                        nn.functional.softmax(teacher_outputs / temperature, dim=1),
                        reduction='batchmean'
                    ) * (temperature * temperature)  # Scale by T^2 as in Hinton et al.
                
                # Combined loss: weighted sum of CE and KD losses
                if teacher is not None:
                    total_loss = ce_weight * ce_loss + kd_weight * kd_loss
                else:
                    total_loss = ce_loss

            if mp:
                scaler.scale(total_loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                total_loss.backward()
                optimizer.step()

            epoch_loss += total_loss.item()
            epoch_ce_loss += ce_loss.item()
            if teacher is not None:
                epoch_kd_loss += kd_loss.item()
            num_batches += 1
            
            # Update progress bar with detailed loss info
            loss_info = {'total': total_loss.item(), 'CE': ce_loss.item()}
            if teacher is not None:
                loss_info['KD'] = kd_loss.item()
            pbar.set_postfix(**loss_info)

        scheduler.step()
        avg_loss = epoch_loss / num_batches
        avg_ce_loss = epoch_ce_loss / num_batches
        avg_kd_loss = epoch_kd_loss / num_batches if teacher is not None else 0.0
        
        epoch_losses.append(avg_loss)
        epoch_ce_losses.append(avg_ce_loss)
        epoch_kd_losses.append(avg_kd_loss)
        
        val_acc = evaluate_new_mixed(val_loader, model, iters=-1, mp=mp)
        epoch_accs.append(val_acc)
        
        print(f"Epoch {epoch+1} - Val Acc: {val_acc:.2f}% | "
              f"Total Loss: {avg_loss:.4f} | CE Loss: {avg_ce_loss:.4f}", end="")
        if teacher is not None:
            print(f" | KD Loss: {avg_kd_loss:.4f}")
        else:
            print()

    return model, epoch_accs, epoch_losses, epoch_ce_losses, epoch_kd_losses


def iterative_prune_and_finetune(model, encoders, decoders, original_weights, device, args, 
                                  selected_layers=None, teacher=None):
    """Iteratively prune encoded weights and edge layers with finetuning."""
    train_loader, val_loader = get_dataloaders_imagenet(args.batch_size)
    
    # Track metrics across all steps
    all_step_accs = []
    all_step_losses = []
    all_step_ce_losses = []
    all_step_kd_losses = []
    
    # Use provided selected_layers or get from args
    if selected_layers is None:
        all_layers = get_layer_names(args)
        if args.skip_qkv:
            selected_layers = [layer for layer in all_layers if 'qkv' not in layer]
        else:
            selected_layers = all_layers
    
    for step in range(args.steps):
        print(f"\nIteration {step+1}/{args.steps}")
        
        # 1. Get encoded weights and prune them
        encoded_weights = {}
        
        # Filter out keys based on selected layers
        valid_keys = []
        weight_keys = ['proj', 'fc1', 'fc2']
        if not args.skip_qkv:
            weight_keys.append('qkv')
        
        for layer in selected_layers:
            for weight_key in weight_keys:
                if weight_key in layer and weight_key in original_weights and weight_key in decoders:
                    valid_keys.append(weight_key)
        valid_keys = list(set(valid_keys))  # Remove duplicates

        # Set encoders and decoders to eval mode for inference
        for encoder in encoders.values():
            encoder.eval()
        for decoder in decoders.values():
            decoder.eval()

        for key in valid_keys:
            if key in original_weights and key in decoders:
                with torch.no_grad():
                    encoded = encoders[key](original_weights[key].to(device))
                    pruned_encoded = apply_pruning_to_tensor(encoded, args.encoded_sparsity)
                    # Decode the pruned encoded weights back to original dimension
                    decoded = decoders[key](pruned_encoded)
                    encoded_weights[key] = decoded
                print_sparsity(pruned_encoded, f"encoded_{key}")
                # Note: Decoded weights won't have exact zeros because decoding is a linear transformation
                # The sparsity in encoded space translates to "effective sparsity" in decoded space
                print(f"  → Decoded weight shape: {decoded.shape}, sparsity in decoded: {((torch.abs(decoded) < 1e-6).sum().item() / decoded.numel() * 100):.2f}%")

        # 2. Update model with decoded pruned weights
        try:
            update_model_weights(model, encoded_weights, total_blocks=args.total_blocks, 
                               selected_layers=selected_layers, 
                               skip_qkv=args.skip_qkv, hidden_dim=args.hidden_dim)
            print("Successfully updated model weights")
            
            # Check sparsity in the actual model layers that were updated
            print("\nSparsity in updated model layers:")
            for i in range(args.total_blocks):
                if f'block_{i}_attn_proj' in selected_layers:
                    weight = model.blocks[i].attn.proj.weight
                    zeros = (torch.abs(weight) < 1e-6).sum().item()
                    total = weight.numel()
                    print(f"  block_{i}_attn_proj: {zeros}/{total} ({100.0 * zeros/total:.2f}%)")
                if f'block_{i}_mlp_fc1' in selected_layers:
                    weight = model.blocks[i].mlp.fc1.weight
                    zeros = (torch.abs(weight) < 1e-6).sum().item()
                    total = weight.numel()
                    print(f"  block_{i}_mlp_fc1: {zeros}/{total} ({100.0 * zeros/total:.2f}%)")
                if f'block_{i}_mlp_fc2' in selected_layers:
                    weight = model.blocks[i].mlp.fc2.weight
                    zeros = (torch.abs(weight) < 1e-6).sum().item()
                    total = weight.numel()
                    print(f"  block_{i}_mlp_fc2: {zeros}/{total} ({100.0 * zeros/total:.2f}%)")
            print()
        except Exception as e:
            print(f"Warning during weight update: {str(e)}")
            import traceback
            traceback.print_exc()

        # 3. Prune patch_embed and head separately
        if args.patch_embed_sparsity > 0 and hasattr(model, 'patch_embed'):
            patch_embed_params = [(model.patch_embed.proj, 'weight')]
            prune.global_unstructured(
                patch_embed_params,
                pruning_method=prune.L1Unstructured,
                amount=args.patch_embed_sparsity
            )
            # Make pruning permanent
            prune.remove(model.patch_embed.proj, 'weight')
            print_sparsity(model.patch_embed.proj, "patch_embed")

        if args.head_sparsity > 0 and hasattr(model, 'head'):
            head_params = [(model.head, 'weight')]
            prune.global_unstructured(
                head_params,
                pruning_method=prune.L1Unstructured,
                amount=args.head_sparsity
            )
            # Make pruning permanent
            prune.remove(model.head, 'weight')
            print_sparsity(model.head, "head")

        # 5. Finetune after pruning with knowledge distillation
        print("\nFinetuning with knowledge distillation...")
        model, epoch_accs, epoch_losses, epoch_ce_losses, epoch_kd_losses = finetune_model(
            model, train_loader, val_loader, device,
            epochs=args.finetune_epochs,
            lr=args.lr,
            mp=args.mixed_precision,
            teacher=teacher,
            ce_weight=args.ce_weight,
            kd_weight=args.kd_weight,
            temperature=args.temperature
        )
        
        all_step_accs.append(epoch_accs)
        all_step_losses.append(epoch_losses)
        all_step_ce_losses.append(epoch_ce_losses)
        all_step_kd_losses.append(epoch_kd_losses)
        
        val_acc = evaluate_new_mixed(val_loader, model, iters=-1, mp=args.mixed_precision)
        print(f"Step {step+1} final validation acc: {val_acc:.2f}%")

    return model, all_step_accs, all_step_losses, all_step_ce_losses, all_step_kd_losses


def plot_training_metrics(all_step_accs, all_step_losses, all_step_ce_losses, all_step_kd_losses, output_dir):
    """Plot accuracy and loss comparisons across pruning steps."""
    os.makedirs(output_dir, exist_ok=True)
    
    # Flatten the metrics for plotting
    all_accs = []
    all_losses = []
    all_ce_losses = []
    all_kd_losses = []
    
    for step_idx, (step_accs, step_losses, step_ce_losses, step_kd_losses) in enumerate(
        zip(all_step_accs, all_step_losses, all_step_ce_losses, all_step_kd_losses)):
        for epoch_idx, (acc, loss, ce_loss, kd_loss) in enumerate(
            zip(step_accs, step_losses, step_ce_losses, step_kd_losses)):
            all_accs.append(acc)
            all_losses.append(loss)
            all_ce_losses.append(ce_loss)
            all_kd_losses.append(kd_loss)
    
    epochs = list(range(1, len(all_accs) + 1))
    
    # Create figure with subplots
    fig, axes = plt.subplots(3, 1, figsize=(12, 12))
    
    # Plot accuracy
    axes[0].plot(epochs, all_accs, marker='o', linewidth=2, markersize=6, color='#2E86AB')
    axes[0].set_xlabel('Training Progress (Step, Epoch)', fontsize=12)
    axes[0].set_ylabel('Validation Accuracy (%)', fontsize=12)
    axes[0].set_title('Validation Accuracy Across Pruning Steps', fontsize=14, fontweight='bold')
    axes[0].grid(True, alpha=0.3)
    if len(all_accs) > 0:
        axes[0].set_ylim([min(all_accs) - 2, max(all_accs) + 2])
    
    # Add step boundaries
    step_boundaries = []
    cum_epochs = 0
    for step_accs in all_step_accs:
        cum_epochs += len(step_accs)
        step_boundaries.append(cum_epochs)
    
    for boundary in step_boundaries[:-1]:
        axes[0].axvline(x=boundary + 0.5, color='red', linestyle='--', alpha=0.5, linewidth=1)
    
    # Plot total loss
    axes[1].plot(epochs, all_losses, marker='s', linewidth=2, markersize=6, color='#A23B72', label='Total Loss')
    axes[1].set_xlabel('Training Progress (Step, Epoch)', fontsize=12)
    axes[1].set_ylabel('Training Loss', fontsize=12)
    axes[1].set_title('Total Training Loss Across Pruning Steps', fontsize=14, fontweight='bold')
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()
    
    for boundary in step_boundaries[:-1]:
        axes[1].axvline(x=boundary + 0.5, color='red', linestyle='--', alpha=0.5, linewidth=1)
    
    # Plot CE and KD losses separately
    axes[2].plot(epochs, all_ce_losses, marker='^', linewidth=2, markersize=6, color='#06A77D', label='CE Loss')
    axes[2].plot(epochs, all_kd_losses, marker='v', linewidth=2, markersize=6, color='#F18F01', label='KD Loss')
    axes[2].set_xlabel('Training Progress (Step, Epoch)', fontsize=12)
    axes[2].set_ylabel('Loss', fontsize=12)
    axes[2].set_title('Cross-Entropy and Knowledge Distillation Losses', fontsize=14, fontweight='bold')
    axes[2].grid(True, alpha=0.3)
    axes[2].legend()
    
    for boundary in step_boundaries[:-1]:
        axes[2].axvline(x=boundary + 0.5, color='red', linestyle='--', alpha=0.5, linewidth=1)
    
    plt.tight_layout()
    accuracy_plot_path = os.path.join(output_dir, 'training_metrics.png')
    plt.savefig(accuracy_plot_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved training metrics plot to {accuracy_plot_path}")
    
    # Create step-wise comparison plot
    fig, ax = plt.subplots(1, 1, figsize=(10, 6))
    
    step_final_accs = [step_accs[-1] if step_accs else 0 for step_accs in all_step_accs]
    step_final_losses = [step_losses[-1] if step_losses else 0 for step_losses in all_step_losses]
    
    x = np.arange(len(step_final_accs))
    width = 0.35
    
    ax2_twin = ax.twinx()
    
    bars1 = ax.bar(x - width/2, step_final_accs, width, label='Final Accuracy (%)', color='#2E86AB', alpha=0.8)
    bars2 = ax2_twin.bar(x + width/2, step_final_losses, width, label='Final Loss', color='#A23B72', alpha=0.8)
    
    ax.set_xlabel('Pruning Step', fontsize=12)
    ax.set_ylabel('Validation Accuracy (%)', fontsize=12, color='#2E86AB')
    ax2_twin.set_ylabel('Training Loss', fontsize=12, color='#A23B72')
    ax.set_title('Final Metrics Comparison Across Pruning Steps', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels([f'Step {i+1}' for i in range(len(step_final_accs))])
    ax.tick_params(axis='y', labelcolor='#2E86AB')
    ax2_twin.tick_params(axis='y', labelcolor='#A23B72')
    ax.grid(True, alpha=0.3, axis='y')
    
    # Add value labels on bars
    for bar in bars1:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.2f}%', ha='center', va='bottom', fontsize=9)
    
    for bar in bars2:
        height = bar.get_height()
        ax2_twin.text(bar.get_x() + bar.get_width()/2., height,
                     f'{height:.3f}', ha='center', va='bottom', fontsize=9)
    
    # Combine legends
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2_twin.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, loc='upper left')
    
    plt.tight_layout()
    comparison_plot_path = os.path.join(output_dir, 'step_comparison.png')
    plt.savefig(comparison_plot_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved step comparison plot to {comparison_plot_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--state_path', type=str, required=True)
    parser.add_argument('--model_name', type=str, default='deit_small_patch16_224')
    parser.add_argument('--dataset', type=str, default='imagenet',
                      choices=['imagenet', 'cifar10'],
                      help='Dataset to use for finetuning')
    parser.add_argument('--batch_size', type=int, default=256)
    parser.add_argument('--device', type=str, default='cuda:0')
    parser.add_argument('--rank', type=int, default=277)
    parser.add_argument('--total_blocks', type=int, default=12)
    parser.add_argument('--mixed_precision', action='store_true')
    parser.add_argument('--skip_qkv', action='store_true', default=False,
                      help='Skip compressing QKV layers')
    
    # Pruning configuration
    parser.add_argument('--encoded_sparsity', type=float, default=0.001,
                      help='Sparsity level for encoded weights (encoder outputs) - default 0.1%%')
    parser.add_argument('--patch_embed_sparsity', type=float, default=0.02,
                      help='Sparsity level for patch embedding layer - default 2%%')
    parser.add_argument('--head_sparsity', type=float, default=0.02,
                      help='Sparsity level for head/classifier layer - default 2%%')
    
    # Training configuration
    parser.add_argument('--steps', type=int, default=1,
                      help='Number of pruning iterations')
    parser.add_argument('--finetune_epochs', type=int, default=1)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--ce_weight', type=float, default=1.0,
                      help='Weight for cross-entropy loss (default: 1.0)')
    parser.add_argument('--kd_weight', type=float, default=0.5,
                      help='Weight for knowledge distillation loss (default: 0.5)')
    parser.add_argument('--temperature', type=float, default=4.0,
                      help='Temperature for knowledge distillation (default: 4.0)')
    parser.add_argument('--use_teacher', action='store_true', default=True,
                      help='Use teacher model (original uncompressed model) for knowledge distillation')
    parser.add_argument('--output_dir', type=str, default=None,
                      help='Directory to save plots (default: same as state_path directory)')

    args = parser.parse_args()

    seed_everything()
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')

    # Load checkpoint and setup model
    state = torch.load(args.state_path, map_location=device)
    args.hidden_dim = 768 if 'base' in args.model_name else 384

    # Initialize models and get original weights
    # model is the original uncompressed model (teacher)
    # compressed_model is the compressed model (student)
    model, compressed_model = get_models(args)
    
    # Set up teacher model for knowledge distillation
    teacher = None
    if args.use_teacher:
        teacher = model  # Use original uncompressed model as teacher
        print("Using original uncompressed model as teacher for knowledge distillation")
    else:
        print("Knowledge distillation disabled (no teacher model)")
    
    # Get selected layers (include QKV if not skipping)
    all_layers = get_layer_names(args)
    if args.skip_qkv:
        selected_layers = [layer for layer in all_layers if 'qkv' not in layer]
    else:
        selected_layers = all_layers
    
    # Load QKV weights from original model if QKV is not being processed
    if args.skip_qkv:
        original_state_dict = compressed_model.state_dict()
        for name, param in original_state_dict.items():
            if 'qkv' in name:
                if name not in state['model_state_dict']:
                    state['model_state_dict'][name] = param

    # Process model blocks (include QKV if not skipping)
    original_weights, input_seq_lens = process_model_blocks(
        model, compressed_model, args, selected_layers=selected_layers, 
        skip_qkv=args.skip_qkv
    )

    # Setup encoders/decoders
    encoders, decoders = get_encoder_decoders(selected_layers, input_seq_lens, args)
    
    # Print what encoders/decoders are available in saved state
    print("\n" + "="*60)
    print("Available in saved model:")
    print("="*60)
    print(f"Encoder states in saved model: {list(state.get('encoder_states', {}).keys())}")
    print(f"Decoder states in saved model: {list(state.get('decoder_states', {}).keys())}")
    print(f"Encoders created: {list(encoders.keys())}")
    print(f"Decoders created: {list(decoders.keys())}")
    
    for key in encoders.keys():
        if key in state.get('encoder_states', {}):
            encoders[key].load_state_dict(state['encoder_states'][key])
            print(f"✅ Loaded encoder: {key}")
        else:
            print(f"⚠️  Warning: Encoder '{key}' not found in saved state")
        if key in state.get('decoder_states', {}):
            decoders[key].load_state_dict(state['decoder_states'][key])
            print(f"✅ Loaded decoder: {key}")
        else:
            print(f"⚠️  Warning: Decoder '{key}' not found in saved state")
    
    # Check if QKV is missing and auto-adjust if needed
    if not args.skip_qkv and 'qkv' not in state.get('encoder_states', {}):
        print("\n" + "="*60)
        print("⚠️  WARNING: QKV encoders/decoders not found in saved model!")
        print("="*60)
        print("The saved model was likely trained with --skip_qkv flag.")
        print("QKV layers will be automatically skipped for pruning.")
        print("To explicitly skip QKV, use --skip_qkv flag.")
        print("="*60 + "\n")
        # Auto-adjust: remove QKV from encoders/decoders if not in saved state
        if 'qkv' in encoders:
            del encoders['qkv']
        if 'qkv' in decoders:
            del decoders['qkv']
        if 'qkv' in original_weights:
            del original_weights['qkv']
        # Update selected_layers to exclude QKV
        selected_layers = [layer for layer in selected_layers if 'qkv' not in layer]

    # Load model state and convert to half if needed
    try:
        compressed_model.load_state_dict(state['model_state_dict'], strict=False)
        if args.skip_qkv:
            print("Model state loaded successfully (with missing QKV keys)")
        else:
            print("Model state loaded successfully")
    except Exception as e:
        print(f"Warning during model loading: {str(e)}")

    if args.mixed_precision:
        change_to_half(compressed_model)

    # Set up output directory for plots
    if args.output_dir is None:
        args.output_dir = os.path.dirname(args.state_path)
    os.makedirs(args.output_dir, exist_ok=True)

    # Iterative pruning and finetuning
    pruned_model, all_step_accs, all_step_losses, all_step_ce_losses, all_step_kd_losses = iterative_prune_and_finetune(
        compressed_model, encoders, decoders, original_weights, device, args, 
        selected_layers=selected_layers, teacher=teacher
    )

    # Generate and save visualization plots
    print("\nGenerating visualization plots...")
    plot_training_metrics(all_step_accs, all_step_losses, all_step_ce_losses, all_step_kd_losses, args.output_dir)

    # Save final pruned model and modules
    out_path = os.path.splitext(args.state_path)[0] + "_encoded_pruned.pth"
    save_dict = {
        'model_state_dict': pruned_model.state_dict(),
        'encoder_states': {k: e.state_dict() for k, e in encoders.items()},
        'decoder_states': {k: d.state_dict() for k, d in decoders.items()},
        'training_metrics': {
            'all_step_accs': all_step_accs,
            'all_step_losses': all_step_losses,
            'all_step_ce_losses': all_step_ce_losses,
            'all_step_kd_losses': all_step_kd_losses
        }
    }
    torch.save(save_dict, out_path)
    print(f'Saved pruned model and modules to {out_path}')


if __name__ == '__main__':
    main()