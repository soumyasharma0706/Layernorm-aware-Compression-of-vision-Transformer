#!/usr/bin/env python3
"""
compare_sparsity_ratios.py

Script to compare different sparsity ratios for encoded weights and first/last layers.
Runs multiple experiments with increasing sparsity ratios and creates comparison graphs.

Example usage:
  python scripts/compare_sparsity_ratios.py \
    --state_path saved_models/small_rank_277/deit_small_patch16_224.pth \
    --model_name deit_small_patch16_224 \
    --num_configs 10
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
from copy import deepcopy

# repo imports
repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)

from src.models import get_models, get_encoder_decoders
from src.utils.model_utils import process_model_blocks, update_model_weights, get_layer_names
from src.utils.data_utils import get_dataloaders_imagenet
from src.utils.metrics import seed_everything, evaluate_new_mixed

# Import functions from prune_encoded_weights.py
import importlib.util
scripts_dir = os.path.dirname(os.path.abspath(__file__))
prune_module_path = os.path.join(scripts_dir, 'prune_encoded_weights.py')
spec = importlib.util.spec_from_file_location("prune_encoded_weights", prune_module_path)
prune_encoded_weights = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prune_encoded_weights)

# Import the functions we need
change_to_half = prune_encoded_weights.change_to_half
apply_pruning_to_tensor = prune_encoded_weights.apply_pruning_to_tensor
print_sparsity = prune_encoded_weights.print_sparsity
finetune_model = prune_encoded_weights.finetune_model
iterative_prune_and_finetune = prune_encoded_weights.iterative_prune_and_finetune


def run_single_experiment(state_path, model_name, encoded_sparsity, patch_embed_sparsity, 
                         head_sparsity, device, args_base, config_idx):
    """
    Run a single pruning experiment with specified sparsity ratios.
    Returns the final metrics.
    """
    print(f"\n{'='*80}")
    print(f"Configuration {config_idx + 1}/10")
    print(f"Encoded Sparsity: {encoded_sparsity*100:.1f}%")
    print(f"Patch Embed Sparsity: {patch_embed_sparsity*100:.1f}%")
    print(f"Head Sparsity: {head_sparsity*100:.1f}%")
    print(f"{'='*80}\n")
    
    # Create a copy of args with specific sparsity values
    args = deepcopy(args_base)
    args.state_path = state_path
    args.model_name = model_name
    args.encoded_sparsity = encoded_sparsity
    args.patch_embed_sparsity = patch_embed_sparsity
    args.head_sparsity = head_sparsity
    args.steps = 1
    args.finetune_epochs = 1
    args.device = device
    
    # Load checkpoint and setup model
    state = torch.load(state_path, map_location=device)
    args.hidden_dim = 768 if 'base' in args.model_name else 384

    # Initialize models and get original weights
    model, compressed_model = get_models(args)
    
    # Set up teacher model for knowledge distillation
    teacher = None
    if args.use_teacher:
        teacher = model
        print("Using original uncompressed model as teacher for knowledge distillation")
    
    # Get selected layers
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

    # Process model blocks
    original_weights, input_seq_lens = process_model_blocks(
        model, compressed_model, args, selected_layers=selected_layers, 
        skip_qkv=args.skip_qkv
    )

    # Setup encoders/decoders
    encoders, decoders = get_encoder_decoders(selected_layers, input_seq_lens, args)
    
    # Load encoder/decoder states
    for key in encoders.keys():
        if key in state.get('encoder_states', {}):
            encoders[key].load_state_dict(state['encoder_states'][key])
        if key in state.get('decoder_states', {}):
            decoders[key].load_state_dict(state['decoder_states'][key])
    
    # Auto-adjust for missing QKV
    if not args.skip_qkv and 'qkv' not in state.get('encoder_states', {}):
        if 'qkv' in encoders:
            del encoders['qkv']
        if 'qkv' in decoders:
            del decoders['qkv']
        if 'qkv' in original_weights:
            del original_weights['qkv']
        selected_layers = [layer for layer in selected_layers if 'qkv' not in layer]

    # Load model state
    try:
        compressed_model.load_state_dict(state['model_state_dict'], strict=False)
    except Exception as e:
        print(f"Warning during model loading: {str(e)}")

    if args.mixed_precision:
        change_to_half(compressed_model)

    # Run iterative pruning and finetuning
    pruned_model, all_step_accs, all_step_losses, all_step_ce_losses, all_step_kd_losses = iterative_prune_and_finetune(
        compressed_model, encoders, decoders, original_weights, device, args, 
        selected_layers=selected_layers, teacher=teacher
    )
    
    # Get final metrics
    train_loader, val_loader = get_dataloaders_imagenet(args.batch_size)
    final_acc = evaluate_new_mixed(val_loader, pruned_model, iters=-1, mp=args.mixed_precision)
    
    # Extract final metrics from the single step
    final_loss = all_step_losses[0][-1] if all_step_losses and all_step_losses[0] else 0.0
    final_ce_loss = all_step_ce_losses[0][-1] if all_step_ce_losses and all_step_ce_losses[0] else 0.0
    final_kd_loss = all_step_kd_losses[0][-1] if all_step_kd_losses and all_step_kd_losses[0] else 0.0
    
    # Clean up
    del model, compressed_model, pruned_model, encoders, decoders, original_weights
    if teacher is not None:
        del teacher
    torch.cuda.empty_cache()
    
    return {
        'encoded_sparsity': encoded_sparsity,
        'patch_embed_sparsity': patch_embed_sparsity,
        'head_sparsity': head_sparsity,
        'final_acc': final_acc,
        'final_loss': final_loss,
        'final_ce_loss': final_ce_loss,
        'final_kd_loss': final_kd_loss,
        'all_step_accs': all_step_accs,
        'all_step_losses': all_step_losses,
        'all_step_ce_losses': all_step_ce_losses,
        'all_step_kd_losses': all_step_kd_losses
    }


def plot_sparsity_comparison(all_results, output_dir):
    """Create comprehensive comparison graphs for different sparsity ratios."""
    os.makedirs(output_dir, exist_ok=True)
    
    # Extract data
    encoded_sparsities = [r['encoded_sparsity'] * 100 for r in all_results]  # Convert to percentage
    patch_embed_sparsities = [r['patch_embed_sparsity'] * 100 for r in all_results]
    head_sparsities = [r['head_sparsity'] * 100 for r in all_results]
    final_accs = [r['final_acc'] for r in all_results]
    final_losses = [r['final_loss'] for r in all_results]
    final_ce_losses = [r['final_ce_loss'] for r in all_results]
    final_kd_losses = [r['final_kd_loss'] for r in all_results]
    
    # Create figure with multiple subplots
    fig = plt.figure(figsize=(16, 12))
    gs = fig.add_gridspec(3, 2, hspace=0.3, wspace=0.3)
    
    # 1. Accuracy vs Encoded Sparsity
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.plot(encoded_sparsities, final_accs, marker='o', linewidth=2.5, markersize=8, 
             color='#2E86AB', label='Validation Accuracy')
    ax1.set_xlabel('Encoded Weight Sparsity (%)', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Validation Accuracy (%)', fontsize=12, fontweight='bold')
    ax1.set_title('Accuracy vs Encoded Weight Sparsity', fontsize=14, fontweight='bold')
    ax1.grid(True, alpha=0.3, linestyle='--')
    ax1.legend(fontsize=11)
    # Add value labels
    for i, (x, y) in enumerate(zip(encoded_sparsities, final_accs)):
        ax1.annotate(f'{y:.2f}%', (x, y), textcoords="offset points", 
                    xytext=(0,10), ha='center', fontsize=9)
    
    # 2. Accuracy vs First/Last Layer Sparsity
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.plot(patch_embed_sparsities, final_accs, marker='s', linewidth=2.5, markersize=8, 
             color='#A23B72', label='Validation Accuracy')
    ax2.set_xlabel('First/Last Layer Sparsity (%)', fontsize=12, fontweight='bold')
    ax2.set_ylabel('Validation Accuracy (%)', fontsize=12, fontweight='bold')
    ax2.set_title('Accuracy vs First/Last Layer Sparsity', fontsize=14, fontweight='bold')
    ax2.grid(True, alpha=0.3, linestyle='--')
    ax2.legend(fontsize=11)
    # Add value labels
    for i, (x, y) in enumerate(zip(patch_embed_sparsities, final_accs)):
        ax2.annotate(f'{y:.2f}%', (x, y), textcoords="offset points", 
                    xytext=(0,10), ha='center', fontsize=9)
    
    # 3. Loss vs Encoded Sparsity
    ax3 = fig.add_subplot(gs[1, 0])
    ax3.plot(encoded_sparsities, final_losses, marker='^', linewidth=2.5, markersize=8, 
             color='#06A77D', label='Total Loss')
    ax3.set_xlabel('Encoded Weight Sparsity (%)', fontsize=12, fontweight='bold')
    ax3.set_ylabel('Training Loss', fontsize=12, fontweight='bold')
    ax3.set_title('Total Loss vs Encoded Weight Sparsity', fontsize=14, fontweight='bold')
    ax3.grid(True, alpha=0.3, linestyle='--')
    ax3.legend(fontsize=11)
    
    # 4. Loss Components vs Encoded Sparsity
    ax4 = fig.add_subplot(gs[1, 1])
    ax4.plot(encoded_sparsities, final_ce_losses, marker='o', linewidth=2.5, markersize=8, 
             color='#06A77D', label='CE Loss')
    ax4.plot(encoded_sparsities, final_kd_losses, marker='v', linewidth=2.5, markersize=8, 
             color='#F18F01', label='KD Loss')
    ax4.set_xlabel('Encoded Weight Sparsity (%)', fontsize=12, fontweight='bold')
    ax4.set_ylabel('Loss', fontsize=12, fontweight='bold')
    ax4.set_title('Loss Components vs Encoded Weight Sparsity', fontsize=14, fontweight='bold')
    ax4.grid(True, alpha=0.3, linestyle='--')
    ax4.legend(fontsize=11)
    
    # 5. Combined Sparsity vs Accuracy (3D-like visualization using color)
    ax5 = fig.add_subplot(gs[2, 0])
    scatter = ax5.scatter(encoded_sparsities, patch_embed_sparsities, c=final_accs, 
                         s=150, cmap='viridis', alpha=0.7, edgecolors='black', linewidth=1.5)
    ax5.set_xlabel('Encoded Weight Sparsity (%)', fontsize=12, fontweight='bold')
    ax5.set_ylabel('First/Last Layer Sparsity (%)', fontsize=12, fontweight='bold')
    ax5.set_title('Accuracy Heatmap (Color = Accuracy)', fontsize=14, fontweight='bold')
    ax5.grid(True, alpha=0.3, linestyle='--')
    cbar = plt.colorbar(scatter, ax=ax5)
    cbar.set_label('Validation Accuracy (%)', fontsize=11, fontweight='bold')
    # Add value labels
    for i, (x, y, acc) in enumerate(zip(encoded_sparsities, patch_embed_sparsities, final_accs)):
        ax5.annotate(f'{acc:.1f}%', (x, y), textcoords="offset points", 
                    xytext=(0,0), ha='center', va='center', fontsize=8, fontweight='bold',
                    color='white' if acc < np.mean(final_accs) else 'black')
    
    # 6. Accuracy Drop vs Sparsity Increase
    ax6 = fig.add_subplot(gs[2, 1])
    if len(final_accs) > 1:
        baseline_acc = final_accs[0]
        accuracy_drops = [baseline_acc - acc for acc in final_accs]
        ax6.plot(encoded_sparsities, accuracy_drops, marker='D', linewidth=2.5, markersize=8, 
                 color='#D62828', label='Accuracy Drop')
        ax6.set_xlabel('Encoded Weight Sparsity (%)', fontsize=12, fontweight='bold')
        ax6.set_ylabel('Accuracy Drop (%)', fontsize=12, fontweight='bold')
        ax6.set_title('Accuracy Degradation vs Sparsity', fontsize=14, fontweight='bold')
        ax6.grid(True, alpha=0.3, linestyle='--')
        ax6.legend(fontsize=11)
        ax6.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
        # Add value labels
        for i, (x, y) in enumerate(zip(encoded_sparsities, accuracy_drops)):
            ax6.annotate(f'{y:.2f}%', (x, y), textcoords="offset points", 
                        xytext=(0,10), ha='center', fontsize=9)
    else:
        ax6.text(0.5, 0.5, 'Need at least 2 configurations\nfor accuracy drop comparison', 
                ha='center', va='center', transform=ax6.transAxes, fontsize=12)
        ax6.set_title('Accuracy Degradation vs Sparsity', fontsize=14, fontweight='bold')
    
    plt.suptitle('Sparsity Ratio Comparison Study', fontsize=16, fontweight='bold', y=0.995)
    plt.tight_layout()
    
    comparison_path = os.path.join(output_dir, 'sparsity_comparison_comprehensive.png')
    plt.savefig(comparison_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved comprehensive comparison plot to {comparison_path}")
    
    # Create a detailed table-style comparison
    fig, ax = plt.subplots(figsize=(14, 8))
    ax.axis('tight')
    ax.axis('off')
    
    table_data = []
    headers = ['Config', 'Encoded\nSparsity (%)', 'First/Last\nSparsity (%)', 
               'Final Acc (%)', 'Total Loss', 'CE Loss', 'KD Loss']
    
    for i, r in enumerate(all_results):
        table_data.append([
            f'{i+1}',
            f'{r["encoded_sparsity"]*100:.1f}',
            f'{r["patch_embed_sparsity"]*100:.1f}',
            f'{r["final_acc"]:.2f}',
            f'{r["final_loss"]:.4f}',
            f'{r["final_ce_loss"]:.4f}',
            f'{r["final_kd_loss"]:.4f}'
        ])
    
    table = ax.table(cellText=table_data, colLabels=headers, cellLoc='center', 
                     loc='center', bbox=[0, 0, 1, 1])
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 2)
    
    # Style the header
    for i in range(len(headers)):
        table[(0, i)].set_facecolor('#2E86AB')
        table[(0, i)].set_text_props(weight='bold', color='white')
    
    # Color code accuracy column
    acc_values = [r['final_acc'] for r in all_results]
    min_acc, max_acc = min(acc_values), max(acc_values)
    for i, acc in enumerate(acc_values):
        # Normalize to 0-1 for color mapping
        norm_acc = (acc - min_acc) / (max_acc - min_acc) if max_acc > min_acc else 0.5
        # Green to red gradient
        color = plt.cm.RdYlGn(norm_acc)
        table[(i+1, 3)].set_facecolor(color)
        if norm_acc < 0.5:
            table[(i+1, 3)].set_text_props(weight='bold', color='white')
    
    plt.title('Detailed Sparsity Configuration Comparison', fontsize=14, fontweight='bold', pad=20)
    table_path = os.path.join(output_dir, 'sparsity_comparison_table.png')
    plt.savefig(table_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved comparison table to {table_path}")


def main():
    parser = argparse.ArgumentParser(description='Compare different sparsity ratios')
    parser.add_argument('--state_path', type=str, required=True,
                      help='Path to the saved model checkpoint')
    parser.add_argument('--model_name', type=str, default='deit_small_patch16_224')
    parser.add_argument('--dataset', type=str, default='imagenet',
                      choices=['imagenet', 'cifar10'])
    parser.add_argument('--batch_size', type=int, default=256)
    parser.add_argument('--device', type=str, default='cuda:0')
    parser.add_argument('--rank', type=int, default=277)
    parser.add_argument('--total_blocks', type=int, default=12)
    parser.add_argument('--mixed_precision', action='store_true')
    parser.add_argument('--skip_qkv', action='store_true', default=False)
    
    # Training configuration
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--ce_weight', type=float, default=1.0)
    parser.add_argument('--kd_weight', type=float, default=0.5)
    parser.add_argument('--temperature', type=float, default=4.0)
    parser.add_argument('--use_teacher', action='store_true', default=True)
    parser.add_argument('--output_dir', type=str, default=None,
                      help='Directory to save comparison plots')
    parser.add_argument('--num_configs', type=int, default=10,
                      help='Number of sparsity configurations to test')
    parser.add_argument('--start_encoded_sparsity', type=float, default=0.001,
                      help='Starting encoded sparsity (default: 0.1% = 0.001)')
    parser.add_argument('--start_layer_sparsity', type=float, default=0.02,
                      help='Starting first/last layer sparsity (default: 2% = 0.02)')
    parser.add_argument('--encoded_sparsity_increment', type=float, default=0.001,
                      help='Increment for encoded sparsity per config (default: 0.1% = 0.001)')
    parser.add_argument('--layer_sparsity_increment', type=float, default=0.01,
                      help='Increment for first/last layer sparsity per config (default: 1% = 0.01)')
    
    args = parser.parse_args()
    
    seed_everything()
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    
    # Set up output directory
    if args.output_dir is None:
        args.output_dir = os.path.join(os.path.dirname(args.state_path), 'sparsity_comparison')
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Generate sparsity configurations
    configs = []
    for i in range(args.num_configs):
        encoded_sparsity = args.start_encoded_sparsity + i * args.encoded_sparsity_increment
        layer_sparsity = args.start_layer_sparsity + i * args.layer_sparsity_increment
        configs.append({
            'encoded_sparsity': encoded_sparsity,
            'patch_embed_sparsity': layer_sparsity,
            'head_sparsity': layer_sparsity
        })
    
    print(f"\n{'='*80}")
    print(f"SPARSITY COMPARISON STUDY")
    print(f"{'='*80}")
    print(f"Total configurations: {args.num_configs}")
    print(f"Encoded sparsity range: {args.start_encoded_sparsity*100:.1f}% - {(args.start_encoded_sparsity + (args.num_configs-1)*args.encoded_sparsity_increment)*100:.1f}%")
    print(f"Layer sparsity range: {args.start_layer_sparsity*100:.1f}% - {(args.start_layer_sparsity + (args.num_configs-1)*args.layer_sparsity_increment)*100:.1f}%")
    print(f"Output directory: {args.output_dir}")
    print(f"{'='*80}\n")
    
    # Run experiments
    all_results = []
    for i, config in enumerate(configs):
        result = run_single_experiment(
            args.state_path,
            args.model_name,
            config['encoded_sparsity'],
            config['patch_embed_sparsity'],
            config['head_sparsity'],
            device,
            args,
            i
        )
        all_results.append(result)
        print(f"\n✓ Configuration {i+1} completed: Acc = {result['final_acc']:.2f}%")
    
    # Generate comparison plots
    print("\n" + "="*80)
    print("Generating comparison plots...")
    print("="*80)
    plot_sparsity_comparison(all_results, args.output_dir)
    
    # Save results to file
    results_path = os.path.join(args.output_dir, 'sparsity_comparison_results.pt')
    torch.save(all_results, results_path)
    print(f"\nSaved all results to {results_path}")
    
    print("\n" + "="*80)
    print("COMPARISON STUDY COMPLETE")
    print("="*80)
    print(f"Results saved in: {args.output_dir}")
    print("="*80 + "\n")


if __name__ == '__main__':
    main()

