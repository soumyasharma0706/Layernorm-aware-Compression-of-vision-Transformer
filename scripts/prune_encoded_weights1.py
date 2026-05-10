# #!/usr/bin/env python3
# """
# prune_encoded_weights.py (fixed v2)

# Key fixes:
# 1. Better key matching logic for encoder/decoder pairs
# 2. Debug output to see what keys are available
# 3. Proper handling of QKV layers
# """
# import argparse
# import os
# import sys
# import copy
# import torch
# import torch.nn as nn
# import torch.nn.utils.prune as prune
# import torch.optim as optim
# from tqdm import tqdm
# import matplotlib
# matplotlib.use('Agg')
# import matplotlib.pyplot as plt
# import numpy as np

# # repo imports
# repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
# if repo_root not in sys.path:
#     sys.path.insert(0, repo_root)

# from src.models import get_models, get_encoder_decoders
# from src.utils.model_utils import process_model_blocks, update_model_weights, get_layer_names
# from src.utils.data_utils import get_dataloaders_imagenet
# from src.utils.metrics import seed_everything, evaluate_new_mixed

# # -------------------------
# # Utility functions
# # -------------------------
# def change_to_half(model):
#     """Convert specific model parameters to half precision."""
#     for module in model.modules():
#         if isinstance(module, nn.LayerNorm):
#             if module.weight is not None:
#                 module.weight.data = module.weight.data.half()
#             if module.bias is not None:
#                 module.bias.data = module.bias.data.half()

#     if hasattr(model, 'pos_embed'):
#         model.pos_embed.data = model.pos_embed.data.half()
#     if hasattr(model, 'cls_token'):
#         model.cls_token.data = model.cls_token.data.half()

#     for name, param in model.named_parameters():
#         if 'bias' in name and param is not None:
#             param.data = param.data.half()


# def prune_with_mask(tensor: torch.Tensor, amount: float):
#     """Return (pruned_tensor, mask) where mask is 1 for kept elements and 0 for pruned."""
#     with torch.no_grad():
#         if amount <= 0.0:
#             return tensor.clone(), torch.ones_like(tensor)
#         numel = tensor.numel()
#         k = int(round(amount * numel))
#         if k == 0:
#             return tensor.clone(), torch.ones_like(tensor)
#         if k >= numel:
#             return torch.zeros_like(tensor), torch.zeros_like(tensor)

#         flat = tensor.view(-1)
#         abs_flat = torch.abs(flat)
#         smallest_vals, smallest_idx = torch.topk(-abs_flat, k, largest=True)
#         mask_flat = torch.ones_like(flat, dtype=torch.float32)
#         mask_flat[smallest_idx] = 0.0
#         mask = mask_flat.view_as(tensor)
#         pruned = tensor * mask
#         return pruned.clone(), mask.clone()


# def apply_mask_to_tensor(tensor: torch.Tensor, mask: torch.Tensor):
#     """In-place apply mask to tensor."""
#     with torch.no_grad():
#         tensor.mul_(mask)


# def print_sparsity(tensor_or_model, name='', eps=1e-8):
#     """Print sparsity of a tensor or model parameters."""
#     if isinstance(tensor_or_model, torch.Tensor):
#         total = tensor_or_model.numel()
#         zeros = (torch.abs(tensor_or_model) < eps).sum().item()
#         print(f"Sparsity {name}: {zeros}/{total} ({100.0 * zeros/total:.2f}%)")
#         return

#     if hasattr(tensor_or_model, 'weight') and tensor_or_model.weight is not None:
#         weight = tensor_or_model.weight.detach()
#         total = weight.numel()
#         zeros = (torch.abs(weight) < eps).sum().item()
#         print(f"Sparsity {name}: {zeros}/{total} ({100.0 * zeros/total:.2f}%)")
#         return

#     total = 0
#     zeros = 0
#     for _, p in tensor_or_model.named_parameters():
#         if p.numel() == 0:
#             continue
#         total += p.numel()
#         zeros += int((torch.abs(p.detach()) < eps).sum().item())
#     if total == 0:
#         print(f"Sparsity {name}: model has no parameters")
#     else:
#         print(f"Model Sparsity {name}: {zeros}/{total} ({100.0 * zeros/total:.2f}%)")


# # -------------------------
# # Finetuning function
# # -------------------------
# def finetune_model(model, train_loader, val_loader, device, epochs=1, lr=1e-4, wd=1e-4,
#                    teacher=None, mp=False, ce_weight=1.0, kd_weight=0.5, temperature=4.0,
#                    encoders=None, decoders=None, encoded_masks=None, original_weights=None,
#                    recon_weight=0.05, recon_keys=None, first_layer_mask=None, last_layer_mask=None):
#     """Finetune model with combined losses and mask enforcement."""

#     model.to(device)
#     if teacher is not None:
#         teacher.to(device)
#         teacher.eval()

#     params = list(model.parameters())
#     if encoders is not None:
#         for e in encoders.values():
#             params += list(e.parameters())
#     if decoders is not None:
#         for d in decoders.values():
#             params += list(d.parameters())

#     optimizer = optim.AdamW(params, lr=lr, weight_decay=wd)
#     scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs), eta_min=1e-6)
#     scaler = torch.cuda.amp.GradScaler(enabled=mp)

#     epoch_accs = []
#     epoch_losses = []
#     epoch_ce_losses = []
#     epoch_kd_losses = []
#     epoch_recon_losses = []

#     device_masks = {}
#     device_orig = {}
#     if encoded_masks is not None:
#         for k, m in encoded_masks.items():
#             device_masks[k] = m.to(device)
#     if original_weights is not None:
#         for k, w in original_weights.items():
#             device_orig[k] = w.to(device)

#     first_mask_dev = first_layer_mask.to(device) if first_layer_mask is not None else None
#     last_mask_dev = last_layer_mask.to(device) if last_layer_mask is not None else None

#     for epoch in range(epochs):
#         model.train()
#         if encoders is not None:
#             for e in encoders.values():
#                 e.train()
#         if decoders is not None:
#             for d in decoders.values():
#                 d.train()

#         epoch_loss = 0.0
#         epoch_ce_loss = 0.0
#         epoch_kd_loss = 0.0
#         epoch_recon_loss = 0.0
#         num_batches = 0

#         pbar = tqdm(train_loader, desc=f'Finetune epoch {epoch+1}/{epochs}')
#         for imgs, targets in pbar:
#             imgs = imgs.to(device, non_blocking=True)
#             targets = targets.to(device, non_blocking=True)

#             optimizer.zero_grad()

#             with torch.cuda.amp.autocast(enabled=mp):
#                 student_outputs = model(imgs)
#                 ce_loss = nn.functional.cross_entropy(student_outputs, targets)

#                 kd_loss = 0.0
#                 if teacher is not None:
#                     with torch.no_grad():
#                         teacher_outputs = teacher(imgs)
#                     kd_loss = nn.functional.kl_div(
#                         nn.functional.log_softmax(student_outputs / temperature, dim=1),
#                         nn.functional.softmax(teacher_outputs / temperature, dim=1),
#                         reduction='batchmean'
#                     ) * (temperature * temperature)

#                 recon_loss = 0.0
#                 if recon_weight > 0 and encoders is not None and decoders is not None and device_masks:
#                     keys_for_recon = recon_keys if recon_keys is not None else list(device_masks.keys())
#                     mse = 0.0
#                     count = 0
#                     sd = model.state_dict()
#                     for key in keys_for_recon:
#                         if key not in device_masks or key not in device_orig:
#                             continue
#                         try:
#                             encoded = encoders[key](device_orig[key])
#                             encoded = encoded * device_masks[key]
#                             decoded = decoders[key](encoded)

#                             model_state = None
#                             if key in sd:
#                                 model_state = sd[key].to(device)
#                             else:
#                                 matches = [n for n in sd.keys() if n.endswith(key)]
#                                 if matches:
#                                     model_state = sd[matches[0]].to(device)

#                             if model_state is not None and model_state.shape == decoded.shape:
#                                 mse += nn.functional.mse_loss(decoded, model_state)
#                                 count += 1
#                         except Exception:
#                             continue
#                     if count > 0:
#                         recon_loss = mse / count

#                 if teacher is not None:
#                     total_loss = ce_weight * ce_loss + kd_weight * kd_loss + recon_weight * recon_loss
#                 else:
#                     total_loss = ce_loss + recon_weight * recon_loss

#             if mp:
#                 scaler.scale(total_loss).backward()
#                 scaler.step(optimizer)
#                 scaler.update()
#             else:
#                 total_loss.backward()
#                 optimizer.step()

#             with torch.no_grad():
#                 if first_mask_dev is not None and hasattr(model, 'patch_embed'):
#                     try:
#                         model.patch_embed.proj.weight.mul_(first_mask_dev)
#                     except Exception:
#                         pass
#                 if last_mask_dev is not None and hasattr(model, 'head'):
#                     try:
#                         model.head.weight.mul_(last_mask_dev)
#                     except Exception:
#                         pass

#             epoch_loss += total_loss.item()
#             epoch_ce_loss += ce_loss.item()
#             epoch_kd_loss += (kd_loss.item() if teacher is not None else 0.0)
#             epoch_recon_loss += (recon_loss.item() if hasattr(recon_loss, 'item') else float(recon_loss))
#             num_batches += 1

#             loss_info = {'total': total_loss.item(), 'CE': ce_loss.item()}
#             if teacher is not None:
#                 loss_info['KD'] = kd_loss.item()
#             if recon_weight > 0:
#                 loss_info['RECON'] = recon_loss.item() if hasattr(recon_loss, 'item') else float(recon_loss)
#             pbar.set_postfix(**loss_info)

#         scheduler.step()
#         avg_loss = epoch_loss / max(1, num_batches)
#         avg_ce_loss = epoch_ce_loss / max(1, num_batches)
#         avg_kd_loss = epoch_kd_loss / max(1, num_batches)
#         avg_recon_loss = epoch_recon_loss / max(1, num_batches)

#         epoch_losses.append(avg_loss)
#         epoch_ce_losses.append(avg_ce_loss)
#         epoch_kd_losses.append(avg_kd_loss)
#         epoch_recon_losses.append(avg_recon_loss)

#         val_acc = evaluate_new_mixed(val_loader, model, iters=-1, mp=mp)
#         epoch_accs.append(val_acc)

#         print(f"Epoch {epoch+1} - Val Acc: {val_acc:.2f}% | Total Loss: {avg_loss:.4f} | CE Loss: {avg_ce_loss:.4f} | Recon Loss: {avg_recon_loss:.6f}")

#     return model, epoch_accs, epoch_losses, epoch_ce_losses, epoch_kd_losses, epoch_recon_losses


# # -------------------------
# # Iterative prune + finetune
# # -------------------------
# def iterative_prune_and_finetune(model, encoders, decoders, original_weights, device, args,
#                                   selected_layers=None, teacher=None):
#     """Iteratively prune encoded weights and edge layers with finetuning."""

#     # Move model to device at the start
#     model.to(device)
    
#     train_loader, val_loader = get_dataloaders_imagenet(args.batch_size)

#     all_step_accs = []
#     all_step_losses = []
#     all_step_ce_losses = []
#     all_step_kd_losses = []
#     all_step_recon_losses = []

#     if selected_layers is None:
#         all_layers = get_layer_names(args)
#         if args.skip_qkv:
#             selected_layers = [layer for layer in all_layers if 'qkv' not in layer]
#         else:
#             selected_layers = all_layers

#     encoded_masks = {}

#     weight_keywords = ['proj', 'fc1', 'fc2']
#     if not args.skip_qkv:
#         weight_keywords.append('qkv')

#     for step in range(args.steps):
#         print(f"\nIteration {step+1}/{args.steps}")
        
#         # **DEBUG: Print available keys**
#         print("\n" + "="*60)
#         print("DEBUG: Key matching information")
#         print("="*60)
#         print(f"Original weights keys ({len(original_weights)}): {list(original_weights.keys())[:5]}...")
#         print(f"Encoder keys ({len(encoders)}): {list(encoders.keys())}")
#         print(f"Decoder keys ({len(decoders)}): {list(decoders.keys())}")
#         print(f"Selected layers ({len(selected_layers)}): {selected_layers[:3]}...")
#         print(f"Weight keywords: {weight_keywords}")
#         print("="*60 + "\n")

#         # **IMPROVED KEY MATCHING**: More flexible matching
#         valid_keys = []
        
#         # Try direct key match first
#         for key in encoders.keys():
#             if key in original_weights:
#                 valid_keys.append(key)
#                 print(f"✓ Direct match: {key}")
        
#         # If no direct matches, try partial matching
#         if len(valid_keys) == 0:
#             print("No direct matches found. Trying partial key matching...")
#             for enc_key in encoders.keys():
#                 for orig_key in original_weights.keys():
#                     # Check if encoder key is a substring of original key or vice versa
#                     if enc_key in orig_key or orig_key in enc_key:
#                         # Also verify it has the right weight type
#                         if any(wk in orig_key for wk in weight_keywords):
#                             valid_keys.append(orig_key)
#                             print(f"✓ Partial match: encoder '{enc_key}' ← original '{orig_key}'")
#                             break
        
#         valid_keys = sorted(set(valid_keys))
#         print(f"\nTotal valid keys for pruning: {len(valid_keys)}")

#         if len(valid_keys) == 0:
#             print("⚠️ No valid encoder/decoder keys matched. Skipping encoded pruning for this iteration.")
#             print("This may be because:")
#             print("  1. The checkpoint encoders were trained on different layer names")
#             print("  2. The model architecture doesn't match the checkpoint")
#             print("  3. All layers are being skipped (e.g., --skip_qkv)")
#         else:
#             for e in encoders.values():
#                 e.eval()
#             for d in decoders.values():
#                 d.eval()

#             # Move encoders and decoders to device for processing
#             for e in encoders.values():
#                 e.to(device)
#             for d in decoders.values():
#                 d.to(device)
            
#             encoded_weights = {}
#             for key in valid_keys:
#                 # Find the matching encoder key
#                 enc_key = key
#                 if key not in encoders:
#                     # Try to find partial match
#                     for ek in encoders.keys():
#                         if ek in key or key in ek:
#                             enc_key = ek
#                             break
                
#                 if enc_key not in encoders or enc_key not in decoders:
#                     print(f"⚠️ Skipping {key}: no encoder/decoder pair")
#                     continue
                    
#                 if key in original_weights:
#                     with torch.no_grad():
#                         src = original_weights[key].to(device)
#                         encoded = encoders[enc_key](src)
#                         pruned_encoded, mask = prune_with_mask(encoded, args.encoded_sparsity)
#                         encoded_masks[key] = mask.cpu()
#                         decoded = decoders[enc_key](pruned_encoded)
#                         if args.hard_decode_threshold is not None and args.hard_decode_threshold > 0:
#                             decoded = decoded.clone()
#                             decoded[torch.abs(decoded) < args.hard_decode_threshold] = 0.0
#                         encoded_weights[key] = decoded.cpu()
#                         print_sparsity(pruned_encoded, f"encoded_{key}")
#                         print(f"  → Decoded weight shape: {decoded.shape}, sparsity: {((torch.abs(decoded) < 1e-6).sum().item() / decoded.numel() * 100):.2f}%")

#             try:
#                 # CRITICAL: Move encoded_weights tensors to device BEFORE calling update_model_weights
#                 # The update_model_weights function assigns these tensors directly as attributes
#                 encoded_weights_on_device = {}
#                 for key, weight in encoded_weights.items():
#                     encoded_weights_on_device[key] = weight.to(device)
                
#                 update_model_weights(model, encoded_weights_on_device, total_blocks=args.total_blocks,
#                                      selected_layers=selected_layers, skip_qkv=args.skip_qkv, hidden_dim=args.hidden_dim)
                
#                 # Additional safety: ensure model is on device
#                 model.to(device)
                
#                 # Fix custom wrapped layers: The CustomFC class stores weight as a plain attribute
#                 # We need to ensure all .weight attributes in CustomFC layers are on the correct device
#                 for i in range(args.total_blocks):
#                     # QKV layer
#                     if hasattr(model.blocks[i].attn, 'qkv') and hasattr(model.blocks[i].attn.qkv, 'weight'):
#                         if model.blocks[i].attn.qkv.weight is not None:
#                             if not isinstance(model.blocks[i].attn.qkv.weight, nn.Parameter):
#                                 w = model.blocks[i].attn.qkv.weight
#                                 if isinstance(w, torch.Tensor) and w.device != device:
#                                     model.blocks[i].attn.qkv.weight = w.to(device)
                    
#                     # Proj layer
#                     if hasattr(model.blocks[i].attn, 'proj') and hasattr(model.blocks[i].attn.proj, 'weight'):
#                         if model.blocks[i].attn.proj.weight is not None:
#                             if not isinstance(model.blocks[i].attn.proj.weight, nn.Parameter):
#                                 w = model.blocks[i].attn.proj.weight
#                                 if isinstance(w, torch.Tensor) and w.device != device:
#                                     model.blocks[i].attn.proj.weight = w.to(device)
                    
#                     # FC1 layer
#                     if hasattr(model.blocks[i].mlp, 'fc1') and hasattr(model.blocks[i].mlp.fc1, 'weight'):
#                         if model.blocks[i].mlp.fc1.weight is not None:
#                             if not isinstance(model.blocks[i].mlp.fc1.weight, nn.Parameter):
#                                 w = model.blocks[i].mlp.fc1.weight
#                                 if isinstance(w, torch.Tensor) and w.device != device:
#                                     model.blocks[i].mlp.fc1.weight = w.to(device)
                    
#                     # FC2 layer
#                     if hasattr(model.blocks[i].mlp, 'fc2') and hasattr(model.blocks[i].mlp.fc2, 'weight'):
#                         if model.blocks[i].mlp.fc2.weight is not None:
#                             if not isinstance(model.blocks[i].mlp.fc2.weight, nn.Parameter):
#                                 w = model.blocks[i].mlp.fc2.weight
#                                 if isinstance(w, torch.Tensor) and w.device != device:
#                                     model.blocks[i].mlp.fc2.weight = w.to(device)
                        
#                 print("✓ Successfully updated model weights with decoded pruned weights")
#             except Exception as e:
#                 print(f"⚠️ Warning during weight update: {str(e)}")
#                 import traceback
#                 traceback.print_exc()

#         first_layer_mask = None
#         last_layer_mask = None

#         if args.patch_embed_sparsity > 0 and hasattr(model, 'patch_embed'):
#             # Ensure layer is on correct device
#             model.patch_embed.to(device)
#             patch_embed_params = [(model.patch_embed.proj, 'weight')]
#             prune.global_unstructured(
#                 patch_embed_params,
#                 pruning_method=prune.L1Unstructured,
#                 amount=args.patch_embed_sparsity
#             )
#             with torch.no_grad():
#                 zero_mask = torch.abs(model.patch_embed.proj.weight.detach()) < 1e-8
#                 first_layer_mask = (~zero_mask).float().cpu()
#             prune.remove(model.patch_embed.proj, 'weight')
#             print_sparsity(model.patch_embed.proj, "patch_embed")

#         if args.head_sparsity > 0 and hasattr(model, 'head'):
#             # Ensure layer is on correct device
#             model.head.to(device)
#             head_params = [(model.head, 'weight')]
#             prune.global_unstructured(
#                 head_params,
#                 pruning_method=prune.L1Unstructured,
#                 amount=args.head_sparsity
#             )
#             with torch.no_grad():
#                 zero_mask = torch.abs(model.head.weight.detach()) < 1e-8
#                 last_layer_mask = (~zero_mask).float().cpu()
#             prune.remove(model.head, 'weight')
#             print_sparsity(model.head, "head")

#         print("\nFinetuning with knowledge distillation and reconstruction loss...")

#         # Ensure entire model is on device before finetuning
#         model.to(device)
        
#         recon_keys = list(encoded_masks.keys()) if encoded_masks else None

#         model, epoch_accs, epoch_losses, epoch_ce_losses, epoch_kd_losses, epoch_recon_losses = finetune_model(
#             model, train_loader, val_loader, device,
#             epochs=args.finetune_epochs,
#             lr=args.lr,
#             mp=args.mixed_precision,
#             teacher=teacher,
#             ce_weight=args.ce_weight,
#             kd_weight=args.kd_weight,
#             temperature=args.temperature,
#             encoders=encoders,
#             decoders=decoders,
#             encoded_masks=encoded_masks,
#             original_weights=original_weights,
#             recon_weight=args.recon_weight,
#             recon_keys=recon_keys,
#             first_layer_mask=first_layer_mask,
#             last_layer_mask=last_layer_mask
#         )

#         all_step_accs.append(epoch_accs)
#         all_step_losses.append(epoch_losses)
#         all_step_ce_losses.append(epoch_ce_losses)
#         all_step_kd_losses.append(epoch_kd_losses)
#         all_step_recon_losses.append(epoch_recon_losses)

#         val_acc = evaluate_new_mixed(val_loader, model, iters=-1, mp=args.mixed_precision)
#         print(f"Step {step+1} final validation acc: {val_acc:.2f}%")

#     return model, all_step_accs, all_step_losses, all_step_ce_losses, all_step_kd_losses, encoded_masks


# # -------------------------
# # Plotting
# # -------------------------
# def plot_training_metrics(all_step_accs, all_step_losses, all_step_ce_losses, all_step_kd_losses, output_dir):
#     os.makedirs(output_dir, exist_ok=True)

#     all_accs = []
#     all_losses = []
#     all_ce_losses = []
#     all_kd_losses = []

#     for step_accs, step_losses, step_ce_losses, step_kd_losses in zip(
#         all_step_accs, all_step_losses, all_step_ce_losses, all_step_kd_losses):
#         for acc, loss, ce_loss, kd_loss in zip(step_accs, step_losses, step_ce_losses, step_kd_losses):
#             all_accs.append(acc)
#             all_losses.append(loss)
#             all_ce_losses.append(ce_loss)
#             all_kd_losses.append(kd_loss)

#     epochs = list(range(1, len(all_accs) + 1))
#     if len(epochs) == 0:
#         print("No training metrics to plot.")
#         return

#     fig, axes = plt.subplots(3, 1, figsize=(12, 12))

#     axes[0].plot(epochs, all_accs, marker='o', linewidth=2, markersize=6)
#     axes[0].set_xlabel('Training Progress', fontsize=12)
#     axes[0].set_ylabel('Validation Accuracy (%)', fontsize=12)
#     axes[0].set_title('Validation Accuracy Across Pruning Steps', fontsize=14, fontweight='bold')
#     axes[0].grid(True, alpha=0.3)
#     if len(all_accs) > 0:
#         axes[0].set_ylim([min(all_accs) - 2, max(all_accs) + 2])

#     step_boundaries = []
#     cum_epochs = 0
#     for step_accs in all_step_accs:
#         cum_epochs += len(step_accs)
#         step_boundaries.append(cum_epochs)

#     for boundary in step_boundaries[:-1]:
#         axes[0].axvline(x=boundary + 0.5, color='red', linestyle='--', alpha=0.5, linewidth=1)

#     axes[1].plot(epochs, all_losses, marker='s', linewidth=2, markersize=6, label='Total Loss')
#     axes[1].set_xlabel('Training Progress', fontsize=12)
#     axes[1].set_ylabel('Training Loss', fontsize=12)
#     axes[1].set_title('Total Training Loss Across Pruning Steps', fontsize=14, fontweight='bold')
#     axes[1].grid(True, alpha=0.3)
#     axes[1].legend()

#     for boundary in step_boundaries[:-1]:
#         axes[1].axvline(x=boundary + 0.5, color='red', linestyle='--', alpha=0.5, linewidth=1)

#     axes[2].plot(epochs, all_ce_losses, marker='^', linewidth=2, markersize=6, label='CE Loss')
#     axes[2].plot(epochs, all_kd_losses, marker='v', linewidth=2, markersize=6, label='KD Loss')
#     axes[2].set_xlabel('Training Progress', fontsize=12)
#     axes[2].set_ylabel('Loss', fontsize=12)
#     axes[2].set_title('Cross-Entropy and Knowledge Distillation Losses', fontsize=14, fontweight='bold')
#     axes[2].grid(True, alpha=0.3)
#     axes[2].legend()

#     for boundary in step_boundaries[:-1]:
#         axes[2].axvline(x=boundary + 0.5, color='red', linestyle='--', alpha=0.5, linewidth=1)

#     plt.tight_layout()
#     accuracy_plot_path = os.path.join(output_dir, 'training_metrics_pruned.png')
#     plt.savefig(accuracy_plot_path, dpi=300, bbox_inches='tight')
#     plt.close()
#     print(f"Saved training metrics plot to {accuracy_plot_path}")


# # -------------------------
# # Main
# # -------------------------
# def main():
#     parser = argparse.ArgumentParser()
#     parser.add_argument('--state_path', type=str, required=True)
#     parser.add_argument('--model_name', type=str, default='deit_small_patch16_224')
#     parser.add_argument('--dataset', type=str, default='imagenet',
#                         choices=['imagenet', 'cifar10'])
#     parser.add_argument('--batch_size', type=int, default=256)
#     parser.add_argument('--device', type=str, default='cuda:0')
#     parser.add_argument('--rank', type=int, default=277)
#     parser.add_argument('--total_blocks', type=int, default=12)
#     parser.add_argument('--mixed_precision', action='store_true')
#     parser.add_argument('--skip_qkv', action='store_true', default=False)

#     parser.add_argument('--encoded_sparsity', type=float, default=0.001)
#     parser.add_argument('--patch_embed_sparsity', type=float, default=0.02)
#     parser.add_argument('--head_sparsity', type=float, default=0.02)
#     parser.add_argument('--hard_decode_threshold', type=float, default=None)

#     parser.add_argument('--steps', type=int, default=1)
#     parser.add_argument('--finetune_epochs', type=int, default=1)
#     parser.add_argument('--lr', type=float, default=1e-4)
#     parser.add_argument('--ce_weight', type=float, default=1.0)
#     parser.add_argument('--kd_weight', type=float, default=0.5)
#     parser.add_argument('--temperature', type=float, default=4.0)
#     parser.add_argument('--use_teacher', action='store_true', default=True)
#     parser.add_argument('--output_dir', type=str, default=None)
#     parser.add_argument('--recon_weight', type=float, default=0.05)

#     args = parser.parse_args()

#     seed_everything()
#     device = torch.device(args.device if torch.cuda.is_available() else 'cpu')

#     # Load checkpoint
#     state = torch.load(args.state_path, map_location='cpu')
#     args.hidden_dim = 768 if 'base' in args.model_name else 384

#     # Check QKV availability
#     print("\n" + "="*60)
#     print("Checking checkpoint contents...")
#     print("="*60)
#     has_qkv_encoders = 'encoder_states' in state and any('qkv' in k for k in state['encoder_states'].keys())
#     print(f"QKV encoders found in checkpoint: {has_qkv_encoders}")
    
#     if not has_qkv_encoders and not args.skip_qkv:
#         print("\n⚠️  QKV encoders not found - automatically enabling --skip_qkv")
#         args.skip_qkv = True
#     print("="*60 + "\n")

#     # Determine selected_layers
#     all_layers = get_layer_names(args)
#     if args.skip_qkv:
#         selected_layers = [layer for layer in all_layers if 'qkv' not in layer]
#         print(f"Skipping QKV layers. Selected layers: {len(selected_layers)}/{len(all_layers)}")
#     else:
#         selected_layers = all_layers
#         print(f"Processing all layers including QKV: {len(selected_layers)}")

#     # Initialize models
#     model, compressed_model = get_models(args)

#     # Load weights
#     try:
#         model.load_state_dict(state['model_state_dict'], strict=False)
#         compressed_model.load_state_dict(state['model_state_dict'], strict=False)
#         print("✓ Loaded checkpoint weights into models")
#     except Exception as e:
#         print(f"⚠️ Warning during model loading: {str(e)}")

#     # Setup teacher
#     teacher = None
#     if args.use_teacher:
#         teacher = model
#         teacher.eval()
#         print("✓ Using teacher for knowledge distillation")

#     # Process model blocks
#     original_weights, input_seq_lens = process_model_blocks(
#         model, compressed_model, args, selected_layers=selected_layers,
#         skip_qkv=args.skip_qkv
#     )

#     # Setup encoders/decoders
#     encoders, decoders = get_encoder_decoders(selected_layers, input_seq_lens, args)

#     # Load encoder/decoder states
#     print("\nLoading encoder/decoder states...")
#     loaded_count = 0
#     for key in encoders.keys():
#         if key in state.get('encoder_states', {}):
#             encoders[key].load_state_dict(state['encoder_states'][key])
#             loaded_count += 1
#         if key in state.get('decoder_states', {}):
#             decoders[key].load_state_dict(state['decoder_states'][key])
#     print(f"✓ Loaded {loaded_count} encoder/decoder pairs")

#     if args.mixed_precision:
#         change_to_half(compressed_model)

#     if args.output_dir is None:
#         args.output_dir = os.path.dirname(args.state_path)
#     os.makedirs(args.output_dir, exist_ok=True)

#     # Run pruning
#     pruned_model, all_step_accs, all_step_losses, all_step_ce_losses, all_step_kd_losses, encoded_masks = iterative_prune_and_finetune(
#         compressed_model, encoders, decoders, original_weights, device, args,
#         selected_layers=selected_layers, teacher=teacher
#     )

#     # Generate plots
#     print("\nGenerating visualization plots...")
#     plot_training_metrics(all_step_accs, all_step_losses, all_step_ce_losses, all_step_kd_losses, args.output_dir)

#     # Save final model
#     out_path = os.path.splitext(args.state_path)[0] + "_encoded_pruned.pth"
#     save_dict = {
#         'model_state_dict': pruned_model.state_dict(),
#         'encoder_states': {k: e.state_dict() for k, e in encoders.items()},
#         'decoder_states': {k: d.state_dict() for k, d in decoders.items()},
#         'training_metrics': {
#             'all_step_accs': all_step_accs,
#             'all_step_losses': all_step_losses,
#             'all_step_ce_losses': all_step_ce_losses,
#             'all_step_kd_losses': all_step_kd_losses
#         },
#         'encoded_masks': {k: v for k, v in encoded_masks.items()}
#     }
#     torch.save(save_dict, out_path)
#     print(f'\n✓ Saved pruned model to {out_path}')

# if __name__ == '__main__':
#     main()



#!/usr/bin/env python3
"""
prune_encoded_weights.py (fixed v2)

Key fixes:
1. Better key matching logic for encoder/decoder pairs
2. Debug output to see what keys are available
3. Proper handling of QKV layers
"""
import argparse
import os
import sys
import copy
import torch
import torch.nn as nn
import torch.nn.utils.prune as prune
import torch.optim as optim
from tqdm import tqdm
import matplotlib
matplotlib.use('Agg')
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

# -------------------------
# Utility functions
# -------------------------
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


def prune_with_mask(tensor: torch.Tensor, amount: float):
    """Return (pruned_tensor, mask) where mask is 1 for kept elements and 0 for pruned."""
    with torch.no_grad():
        if amount <= 0.0:
            return tensor.clone(), torch.ones_like(tensor)
        numel = tensor.numel()
        k = int(round(amount * numel))
        if k == 0:
            return tensor.clone(), torch.ones_like(tensor)
        if k >= numel:
            return torch.zeros_like(tensor), torch.zeros_like(tensor)

        flat = tensor.view(-1)
        abs_flat = torch.abs(flat)
        smallest_vals, smallest_idx = torch.topk(-abs_flat, k, largest=True)
        mask_flat = torch.ones_like(flat, dtype=torch.float32)
        mask_flat[smallest_idx] = 0.0
        mask = mask_flat.view_as(tensor)
        pruned = tensor * mask
        return pruned.clone(), mask.clone()


def apply_mask_to_tensor(tensor: torch.Tensor, mask: torch.Tensor):
    """In-place apply mask to tensor."""
    with torch.no_grad():
        tensor.mul_(mask)


def print_sparsity(tensor_or_model, name='', eps=1e-8):
    """Print sparsity of a tensor or model parameters."""
    if isinstance(tensor_or_model, torch.Tensor):
        total = tensor_or_model.numel()
        zeros = (torch.abs(tensor_or_model) < eps).sum().item()
        print(f"Sparsity {name}: {zeros}/{total} ({100.0 * zeros/total:.2f}%)")
        return

    if hasattr(tensor_or_model, 'weight') and tensor_or_model.weight is not None:
        weight = tensor_or_model.weight.detach()
        total = weight.numel()
        zeros = (torch.abs(weight) < eps).sum().item()
        print(f"Sparsity {name}: {zeros}/{total} ({100.0 * zeros/total:.2f}%)")
        return

    total = 0
    zeros = 0
    for _, p in tensor_or_model.named_parameters():
        if p.numel() == 0:
            continue
        total += p.numel()
        zeros += int((torch.abs(p.detach()) < eps).sum().item())
    if total == 0:
        print(f"Sparsity {name}: model has no parameters")
    else:
        print(f"Model Sparsity {name}: {zeros}/{total} ({100.0 * zeros/total:.2f}%)")


# -------------------------
# Finetuning function
# -------------------------
def finetune_model(model, train_loader, val_loader, device, epochs=1, lr=1e-4, wd=1e-4,
                   teacher=None, mp=False, ce_weight=1.0, kd_weight=0.5, temperature=4.0,
                   encoders=None, decoders=None, encoded_masks=None, original_weights=None,
                   recon_weight=0.05, recon_keys=None, first_layer_mask=None, last_layer_mask=None):
    """Finetune model with combined losses and mask enforcement."""

    model.to(device)
    
    # MEMORY OPTIMIZATION: Keep teacher on CPU, only move to GPU when needed
    teacher_device = 'cpu' if teacher is not None else None
    if teacher is not None:
        teacher.to(teacher_device)
        teacher.eval()

    params = list(model.parameters())
    
    # MEMORY OPTIMIZATION: Keep encoders/decoders on CPU during training
    # They're only used during reconstruction loss computation
    if encoders is not None:
        for e in encoders.values():
            e.to('cpu')
            # Don't add to optimizer params during finetuning - they're frozen
    if decoders is not None:
        for d in decoders.values():
            d.to('cpu')

    optimizer = optim.AdamW(params, lr=lr, weight_decay=wd)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs), eta_min=1e-6)
    scaler = torch.cuda.amp.GradScaler(enabled=mp)

    epoch_accs = []
    epoch_losses = []
    epoch_ce_losses = []
    epoch_kd_losses = []
    epoch_recon_losses = []

    device_masks = {}
    device_orig = {}
    if encoded_masks is not None:
        for k, m in encoded_masks.items():
            device_masks[k] = m  # Keep on CPU
    if original_weights is not None:
        for k, w in original_weights.items():
            device_orig[k] = w  # Keep on CPU

    first_mask_dev = first_layer_mask.to(device) if first_layer_mask is not None else None
    last_mask_dev = last_layer_mask.to(device) if last_layer_mask is not None else None

    for epoch in range(epochs):
        model.train()
        if encoders is not None:
            for e in encoders.values():
                e.train()
        if decoders is not None:
            for d in decoders.values():
                d.train()

        epoch_loss = 0.0
        epoch_ce_loss = 0.0
        epoch_kd_loss = 0.0
        epoch_recon_loss = 0.0
        num_batches = 0

        pbar = tqdm(train_loader, desc=f'Finetune epoch {epoch+1}/{epochs}')
        for imgs, targets in pbar:
            imgs = imgs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            optimizer.zero_grad()

            with torch.cuda.amp.autocast(enabled=mp):
                student_outputs = model(imgs)
                ce_loss = nn.functional.cross_entropy(student_outputs, targets)

                kd_loss = 0.0
                if teacher is not None:
                    with torch.no_grad():
                        # Move teacher to GPU temporarily for inference
                        teacher.to(device)
                        teacher_outputs = teacher(imgs)
                        teacher.to(teacher_device)  # Move back to CPU to save memory
                    kd_loss = nn.functional.kl_div(
                        nn.functional.log_softmax(student_outputs / temperature, dim=1),
                        nn.functional.softmax(teacher_outputs / temperature, dim=1),
                        reduction='batchmean'
                    ) * (temperature * temperature)

                recon_loss = 0.0
                if recon_weight > 0 and encoders is not None and decoders is not None and device_masks:
                    keys_for_recon = recon_keys if recon_keys is not None else list(device_masks.keys())
                    mse = 0.0
                    count = 0
                    sd = model.state_dict()
                    for key in keys_for_recon:
                        if key not in device_masks or key not in device_orig:
                            continue
                        try:
                            # Move encoder/decoder to GPU temporarily
                            encoders[key].to(device)
                            decoders[key].to(device)
                            
                            encoded = encoders[key](device_orig[key].to(device))
                            encoded = encoded * device_masks[key].to(device)
                            decoded = decoders[key](encoded)
                            
                            # Move back to CPU
                            encoders[key].to('cpu')
                            decoders[key].to('cpu')

                            model_state = None
                            if key in sd:
                                model_state = sd[key].to(device)
                            else:
                                matches = [n for n in sd.keys() if n.endswith(key)]
                                if matches:
                                    model_state = sd[matches[0]].to(device)

                            if model_state is not None and model_state.shape == decoded.shape:
                                mse += nn.functional.mse_loss(decoded, model_state)
                                count += 1
                        except Exception:
                            continue
                    if count > 0:
                        recon_loss = mse / count

                if teacher is not None:
                    total_loss = ce_weight * ce_loss + kd_weight * kd_loss + recon_weight * recon_loss
                else:
                    total_loss = ce_loss + recon_weight * recon_loss

            if mp:
                scaler.scale(total_loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                total_loss.backward()
                optimizer.step()

            with torch.no_grad():
                if first_mask_dev is not None and hasattr(model, 'patch_embed'):
                    try:
                        model.patch_embed.proj.weight.mul_(first_mask_dev)
                    except Exception:
                        pass
                if last_mask_dev is not None and hasattr(model, 'head'):
                    try:
                        model.head.weight.mul_(last_mask_dev)
                    except Exception:
                        pass

            epoch_loss += total_loss.item()
            epoch_ce_loss += ce_loss.item()
            epoch_kd_loss += (kd_loss.item() if teacher is not None else 0.0)
            epoch_recon_loss += (recon_loss.item() if hasattr(recon_loss, 'item') else float(recon_loss))
            num_batches += 1

            loss_info = {'total': total_loss.item(), 'CE': ce_loss.item()}
            if teacher is not None:
                loss_info['KD'] = kd_loss.item()
            if recon_weight > 0:
                loss_info['RECON'] = recon_loss.item() if hasattr(recon_loss, 'item') else float(recon_loss)
            pbar.set_postfix(**loss_info)

        scheduler.step()
        avg_loss = epoch_loss / max(1, num_batches)
        avg_ce_loss = epoch_ce_loss / max(1, num_batches)
        avg_kd_loss = epoch_kd_loss / max(1, num_batches)
        avg_recon_loss = epoch_recon_loss / max(1, num_batches)

        epoch_losses.append(avg_loss)
        epoch_ce_losses.append(avg_ce_loss)
        epoch_kd_losses.append(avg_kd_loss)
        epoch_recon_losses.append(avg_recon_loss)

        val_acc = evaluate_new_mixed(val_loader, model, iters=-1, mp=mp)
        epoch_accs.append(val_acc)

        print(f"Epoch {epoch+1} - Val Acc: {val_acc:.2f}% | Total Loss: {avg_loss:.4f} | CE Loss: {avg_ce_loss:.4f} | Recon Loss: {avg_recon_loss:.6f}")

    return model, epoch_accs, epoch_losses, epoch_ce_losses, epoch_kd_losses, epoch_recon_losses


# -------------------------
# Iterative prune + finetune
# -------------------------
def iterative_prune_and_finetune(model, encoders, decoders, original_weights, device, args,
                                  selected_layers=None, teacher=None):
    """Iteratively prune encoded weights and edge layers with finetuning."""

    # Move model to device at the start
    model.to(device)
    
    train_loader, val_loader = get_dataloaders_imagenet(args.batch_size)

    all_step_accs = []
    all_step_losses = []
    all_step_ce_losses = []
    all_step_kd_losses = []
    all_step_recon_losses = []

    if selected_layers is None:
        all_layers = get_layer_names(args)
        if args.skip_qkv:
            selected_layers = [layer for layer in all_layers if 'qkv' not in layer]
        else:
            selected_layers = all_layers

    encoded_masks = {}

    weight_keywords = ['proj', 'fc1', 'fc2']
    if not args.skip_qkv:
        weight_keywords.append('qkv')

    for step in range(args.steps):
        print(f"\nIteration {step+1}/{args.steps}")
        
        # **DEBUG: Print available keys**
        print("\n" + "="*60)
        print("DEBUG: Key matching information")
        print("="*60)
        print(f"Original weights keys ({len(original_weights)}): {list(original_weights.keys())[:5]}...")
        print(f"Encoder keys ({len(encoders)}): {list(encoders.keys())}")
        print(f"Decoder keys ({len(decoders)}): {list(decoders.keys())}")
        print(f"Selected layers ({len(selected_layers)}): {selected_layers[:3]}...")
        print(f"Weight keywords: {weight_keywords}")
        print("="*60 + "\n")

        # **IMPROVED KEY MATCHING**: More flexible matching
        valid_keys = []
        
        # Try direct key match first
        for key in encoders.keys():
            if key in original_weights:
                valid_keys.append(key)
                print(f"✓ Direct match: {key}")
        
        # If no direct matches, try partial matching
        if len(valid_keys) == 0:
            print("No direct matches found. Trying partial key matching...")
            for enc_key in encoders.keys():
                for orig_key in original_weights.keys():
                    # Check if encoder key is a substring of original key or vice versa
                    if enc_key in orig_key or orig_key in enc_key:
                        # Also verify it has the right weight type
                        if any(wk in orig_key for wk in weight_keywords):
                            valid_keys.append(orig_key)
                            print(f"✓ Partial match: encoder '{enc_key}' ← original '{orig_key}'")
                            break
        
        valid_keys = sorted(set(valid_keys))
        print(f"\nTotal valid keys for pruning: {len(valid_keys)}")

        if len(valid_keys) == 0:
            print("⚠️ No valid encoder/decoder keys matched. Skipping encoded pruning for this iteration.")
            print("This may be because:")
            print("  1. The checkpoint encoders were trained on different layer names")
            print("  2. The model architecture doesn't match the checkpoint")
            print("  3. All layers are being skipped (e.g., --skip_qkv)")
        else:
            for e in encoders.values():
                e.eval()
            for d in decoders.values():
                d.eval()

            # Move encoders and decoders to device for processing
            for e in encoders.values():
                e.to(device)
            for d in decoders.values():
                d.to(device)
            
            encoded_weights = {}
            for key in valid_keys:
                # Find the matching encoder key
                enc_key = key
                if key not in encoders:
                    # Try to find partial match
                    for ek in encoders.keys():
                        if ek in key or key in ek:
                            enc_key = ek
                            break
                
                if enc_key not in encoders or enc_key not in decoders:
                    print(f"⚠️ Skipping {key}: no encoder/decoder pair")
                    continue
                    
                if key in original_weights:
                    with torch.no_grad():
                        src = original_weights[key].to(device)
                        encoded = encoders[enc_key](src)
                        pruned_encoded, mask = prune_with_mask(encoded, args.encoded_sparsity)
                        encoded_masks[key] = mask.cpu()
                        decoded = decoders[enc_key](pruned_encoded)
                        if args.hard_decode_threshold is not None and args.hard_decode_threshold > 0:
                            decoded = decoded.clone()
                            decoded[torch.abs(decoded) < args.hard_decode_threshold] = 0.0
                        encoded_weights[key] = decoded.cpu()
                        print_sparsity(pruned_encoded, f"encoded_{key}")
                        print(f"  → Decoded weight shape: {decoded.shape}, sparsity: {((torch.abs(decoded) < 1e-6).sum().item() / decoded.numel() * 100):.2f}%")

            try:
                # CRITICAL: Move encoded_weights tensors to device BEFORE calling update_model_weights
                # The update_model_weights function assigns these tensors directly as attributes
                encoded_weights_on_device = {}
                for key, weight in encoded_weights.items():
                    encoded_weights_on_device[key] = weight.to(device)
                
                update_model_weights(model, encoded_weights_on_device, total_blocks=args.total_blocks,
                                     selected_layers=selected_layers, skip_qkv=args.skip_qkv, hidden_dim=args.hidden_dim)
                
                # Additional safety: ensure model is on device
                model.to(device)
                
                # Fix custom wrapped layers: The CustomFC class stores weight as a plain attribute
                # We need to ensure all .weight attributes in CustomFC layers are on the correct device
                for i in range(args.total_blocks):
                    # QKV layer
                    if hasattr(model.blocks[i].attn, 'qkv') and hasattr(model.blocks[i].attn.qkv, 'weight'):
                        if model.blocks[i].attn.qkv.weight is not None:
                            if not isinstance(model.blocks[i].attn.qkv.weight, nn.Parameter):
                                w = model.blocks[i].attn.qkv.weight
                                if isinstance(w, torch.Tensor) and w.device != device:
                                    model.blocks[i].attn.qkv.weight = w.to(device)
                    
                    # Proj layer
                    if hasattr(model.blocks[i].attn, 'proj') and hasattr(model.blocks[i].attn.proj, 'weight'):
                        if model.blocks[i].attn.proj.weight is not None:
                            if not isinstance(model.blocks[i].attn.proj.weight, nn.Parameter):
                                w = model.blocks[i].attn.proj.weight
                                if isinstance(w, torch.Tensor) and w.device != device:
                                    model.blocks[i].attn.proj.weight = w.to(device)
                    
                    # FC1 layer
                    if hasattr(model.blocks[i].mlp, 'fc1') and hasattr(model.blocks[i].mlp.fc1, 'weight'):
                        if model.blocks[i].mlp.fc1.weight is not None:
                            if not isinstance(model.blocks[i].mlp.fc1.weight, nn.Parameter):
                                w = model.blocks[i].mlp.fc1.weight
                                if isinstance(w, torch.Tensor) and w.device != device:
                                    model.blocks[i].mlp.fc1.weight = w.to(device)
                    
                    # FC2 layer
                    if hasattr(model.blocks[i].mlp, 'fc2') and hasattr(model.blocks[i].mlp.fc2, 'weight'):
                        if model.blocks[i].mlp.fc2.weight is not None:
                            if not isinstance(model.blocks[i].mlp.fc2.weight, nn.Parameter):
                                w = model.blocks[i].mlp.fc2.weight
                                if isinstance(w, torch.Tensor) and w.device != device:
                                    model.blocks[i].mlp.fc2.weight = w.to(device)
                        
                print("✓ Successfully updated model weights with decoded pruned weights")
            except Exception as e:
                print(f"⚠️ Warning during weight update: {str(e)}")
                import traceback
                traceback.print_exc()

        first_layer_mask = None
        last_layer_mask = None

        if args.patch_embed_sparsity > 0 and hasattr(model, 'patch_embed'):
            # Ensure layer is on correct device
            model.patch_embed.to(device)
            patch_embed_params = [(model.patch_embed.proj, 'weight')]
            prune.global_unstructured(
                patch_embed_params,
                pruning_method=prune.L1Unstructured,
                amount=args.patch_embed_sparsity
            )
            with torch.no_grad():
                zero_mask = torch.abs(model.patch_embed.proj.weight.detach()) < 1e-8
                first_layer_mask = (~zero_mask).float().cpu()
            prune.remove(model.patch_embed.proj, 'weight')
            print_sparsity(model.patch_embed.proj, "patch_embed")

        if args.head_sparsity > 0 and hasattr(model, 'head'):
            # Ensure layer is on correct device
            model.head.to(device)
            head_params = [(model.head, 'weight')]
            prune.global_unstructured(
                head_params,
                pruning_method=prune.L1Unstructured,
                amount=args.head_sparsity
            )
            with torch.no_grad():
                zero_mask = torch.abs(model.head.weight.detach()) < 1e-8
                last_layer_mask = (~zero_mask).float().cpu()
            prune.remove(model.head, 'weight')
            print_sparsity(model.head, "head")

        print("\nFinetuning with knowledge distillation and reconstruction loss...")

        # Ensure entire model is on device before finetuning
        model.to(device)
        
        recon_keys = list(encoded_masks.keys()) if encoded_masks else None

        model, epoch_accs, epoch_losses, epoch_ce_losses, epoch_kd_losses, epoch_recon_losses = finetune_model(
            model, train_loader, val_loader, device,
            epochs=args.finetune_epochs,
            lr=args.lr,
            mp=args.mixed_precision,
            teacher=teacher,
            ce_weight=args.ce_weight,
            kd_weight=args.kd_weight,
            temperature=args.temperature,
            encoders=encoders,
            decoders=decoders,
            encoded_masks=encoded_masks,
            original_weights=original_weights,
            recon_weight=args.recon_weight,
            recon_keys=recon_keys,
            first_layer_mask=first_layer_mask,
            last_layer_mask=last_layer_mask
        )

        all_step_accs.append(epoch_accs)
        all_step_losses.append(epoch_losses)
        all_step_ce_losses.append(epoch_ce_losses)
        all_step_kd_losses.append(epoch_kd_losses)
        all_step_recon_losses.append(epoch_recon_losses)

        val_acc = evaluate_new_mixed(val_loader, model, iters=-1, mp=args.mixed_precision)
        print(f"Step {step+1} final validation acc: {val_acc:.2f}%")

    return model, all_step_accs, all_step_losses, all_step_ce_losses, all_step_kd_losses, encoded_masks


# -------------------------
# Plotting
# -------------------------
def plot_training_metrics(all_step_accs, all_step_losses, all_step_ce_losses, all_step_kd_losses, output_dir):
    os.makedirs(output_dir, exist_ok=True)

    all_accs = []
    all_losses = []
    all_ce_losses = []
    all_kd_losses = []

    for step_accs, step_losses, step_ce_losses, step_kd_losses in zip(
        all_step_accs, all_step_losses, all_step_ce_losses, all_step_kd_losses):
        for acc, loss, ce_loss, kd_loss in zip(step_accs, step_losses, step_ce_losses, step_kd_losses):
            all_accs.append(acc)
            all_losses.append(loss)
            all_ce_losses.append(ce_loss)
            all_kd_losses.append(kd_loss)

    epochs = list(range(1, len(all_accs) + 1))
    if len(epochs) == 0:
        print("No training metrics to plot.")
        return

    fig, axes = plt.subplots(3, 1, figsize=(12, 12))

    axes[0].plot(epochs, all_accs, marker='o', linewidth=2, markersize=6)
    axes[0].set_xlabel('Training Progress', fontsize=12)
    axes[0].set_ylabel('Validation Accuracy (%)', fontsize=12)
    axes[0].set_title('Validation Accuracy Across Pruning Steps', fontsize=14, fontweight='bold')
    axes[0].grid(True, alpha=0.3)
    if len(all_accs) > 0:
        axes[0].set_ylim([min(all_accs) - 2, max(all_accs) + 2])

    step_boundaries = []
    cum_epochs = 0
    for step_accs in all_step_accs:
        cum_epochs += len(step_accs)
        step_boundaries.append(cum_epochs)

    for boundary in step_boundaries[:-1]:
        axes[0].axvline(x=boundary + 0.5, color='red', linestyle='--', alpha=0.5, linewidth=1)

    axes[1].plot(epochs, all_losses, marker='s', linewidth=2, markersize=6, label='Total Loss')
    axes[1].set_xlabel('Training Progress', fontsize=12)
    axes[1].set_ylabel('Training Loss', fontsize=12)
    axes[1].set_title('Total Training Loss Across Pruning Steps', fontsize=14, fontweight='bold')
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    for boundary in step_boundaries[:-1]:
        axes[1].axvline(x=boundary + 0.5, color='red', linestyle='--', alpha=0.5, linewidth=1)

    axes[2].plot(epochs, all_ce_losses, marker='^', linewidth=2, markersize=6, label='CE Loss')
    axes[2].plot(epochs, all_kd_losses, marker='v', linewidth=2, markersize=6, label='KD Loss')
    axes[2].set_xlabel('Training Progress', fontsize=12)
    axes[2].set_ylabel('Loss', fontsize=12)
    axes[2].set_title('Cross-Entropy and Knowledge Distillation Losses', fontsize=14, fontweight='bold')
    axes[2].grid(True, alpha=0.3)
    axes[2].legend()

    for boundary in step_boundaries[:-1]:
        axes[2].axvline(x=boundary + 0.5, color='red', linestyle='--', alpha=0.5, linewidth=1)

    plt.tight_layout()
    accuracy_plot_path = os.path.join(output_dir, 'training_metrics_pruned.png')
    plt.savefig(accuracy_plot_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved training metrics plot to {accuracy_plot_path}")


# -------------------------
# Main
# -------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--state_path', type=str, required=True)
    parser.add_argument('--model_name', type=str, default='deit_small_patch16_224')
    parser.add_argument('--dataset', type=str, default='imagenet',
                        choices=['imagenet', 'cifar10'])
    parser.add_argument('--batch_size', type=int, default=256)
    parser.add_argument('--accumulation_steps', type=int, default=1,
                        help='Gradient accumulation steps to reduce memory usage')
    parser.add_argument('--device', type=str, default='cuda:0')
    parser.add_argument('--rank', type=int, default=277)
    parser.add_argument('--total_blocks', type=int, default=12)
    parser.add_argument('--mixed_precision', action='store_true')
    parser.add_argument('--skip_qkv', action='store_true', default=False)

    parser.add_argument('--encoded_sparsity', type=float, default=0.001)
    parser.add_argument('--patch_embed_sparsity', type=float, default=0.02)
    parser.add_argument('--head_sparsity', type=float, default=0.02)
    parser.add_argument('--hard_decode_threshold', type=float, default=None)

    parser.add_argument('--steps', type=int, default=1)
    parser.add_argument('--finetune_epochs', type=int, default=1)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--ce_weight', type=float, default=1.0)
    parser.add_argument('--kd_weight', type=float, default=0.5)
    parser.add_argument('--temperature', type=float, default=4.0)
    parser.add_argument('--use_teacher', action='store_true', default=True)
    parser.add_argument('--output_dir', type=str, default=None)
    parser.add_argument('--recon_weight', type=float, default=0.05)

    args = parser.parse_args()

    seed_everything()
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')

    # Load checkpoint
    state = torch.load(args.state_path, map_location='cpu')
    args.hidden_dim = 768 if 'base' in args.model_name else 384

    # Check QKV availability
    print("\n" + "="*60)
    print("Checking checkpoint contents...")
    print("="*60)
    has_qkv_encoders = 'encoder_states' in state and any('qkv' in k for k in state['encoder_states'].keys())
    print(f"QKV encoders found in checkpoint: {has_qkv_encoders}")
    
    if not has_qkv_encoders and not args.skip_qkv:
        print("\n⚠️  QKV encoders not found - automatically enabling --skip_qkv")
        args.skip_qkv = True
    print("="*60 + "\n")

    # Determine selected_layers
    all_layers = get_layer_names(args)
    if args.skip_qkv:
        selected_layers = [layer for layer in all_layers if 'qkv' not in layer]
        print(f"Skipping QKV layers. Selected layers: {len(selected_layers)}/{len(all_layers)}")
    else:
        selected_layers = all_layers
        print(f"Processing all layers including QKV: {len(selected_layers)}")

    # Initialize models
    model, compressed_model = get_models(args)

    # Load weights
    try:
        model.load_state_dict(state['model_state_dict'], strict=False)
        compressed_model.load_state_dict(state['model_state_dict'], strict=False)
        print("✓ Loaded checkpoint weights into models")
    except Exception as e:
        print(f"⚠️ Warning during model loading: {str(e)}")

    # Setup teacher
    teacher = None
    if args.use_teacher:
        teacher = model
        teacher.eval()
        print("✓ Using teacher for knowledge distillation")

    # Process model blocks
    original_weights, input_seq_lens = process_model_blocks(
        model, compressed_model, args, selected_layers=selected_layers,
        skip_qkv=args.skip_qkv
    )

    # Setup encoders/decoders
    encoders, decoders = get_encoder_decoders(selected_layers, input_seq_lens, args)

    # Load encoder/decoder states
    print("\nLoading encoder/decoder states...")
    loaded_count = 0
    for key in encoders.keys():
        if key in state.get('encoder_states', {}):
            encoders[key].load_state_dict(state['encoder_states'][key])
            loaded_count += 1
        if key in state.get('decoder_states', {}):
            decoders[key].load_state_dict(state['decoder_states'][key])
    print(f"✓ Loaded {loaded_count} encoder/decoder pairs")

    if args.mixed_precision:
        change_to_half(compressed_model)

    if args.output_dir is None:
        args.output_dir = os.path.dirname(args.state_path)
    os.makedirs(args.output_dir, exist_ok=True)

    # Run pruning
    pruned_model, all_step_accs, all_step_losses, all_step_ce_losses, all_step_kd_losses, encoded_masks = iterative_prune_and_finetune(
        compressed_model, encoders, decoders, original_weights, device, args,
        selected_layers=selected_layers, teacher=teacher
    )

    # Generate plots
    print("\nGenerating visualization plots...")
    plot_training_metrics(all_step_accs, all_step_losses, all_step_ce_losses, all_step_kd_losses, args.output_dir)

    # Save final model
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
        },
        'encoded_masks': {k: v for k, v in encoded_masks.items()}
    }
    torch.save(save_dict, out_path)
    print(f'\n✓ Saved pruned model to {out_path}')

if __name__ == '__main__':
    main()