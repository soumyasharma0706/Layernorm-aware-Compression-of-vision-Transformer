#!/usr/bin/env python3
import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
import os
from tqdm import tqdm

# Import local modules
from src.models import get_models, get_encoder_decoders
from src.utils.data_utils import get_dataloaders_imagenet, get_dataloaders_cifar10
from src.utils.metrics import seed_everything
from src.utils.model_utils import process_model_blocks, update_model_weights, get_layer_names

# ------------------ 0. Helper Functions ------------------
def change_to_half(compressed_model):
    """Convert specific layers to half precision as in reference code."""
    # Iterate through all modules in the model
    for module in compressed_model.modules():
        if isinstance(module, torch.nn.LayerNorm):
            if module.weight is not None:
                module.weight.data = module.weight.data.half()
            if module.bias is not None:
                module.bias.data = module.bias.data.half()

    # Convert pos_embed to half if it exists in the model
    if hasattr(compressed_model, 'pos_embed'):
        compressed_model.pos_embed.data = compressed_model.pos_embed.data.half()
        
    if hasattr(compressed_model, 'cls_token'):
        compressed_model.cls_token.data = compressed_model.cls_token.data.half()
    
    # Convert all bias parameters to half precision
    for name, param in compressed_model.named_parameters():
        if 'bias' in name and param is not None:
            param.data = param.data.half()

# ------------------ 1. Model Loader ------------------
def load_models(args, device):
    """
    Load models using the original get_models function from src.
    """
    print(f"-> Loading {args.model_name} for {args.dataset}")
    
    # Load checkpoint
    if not os.path.exists(args.state_path):
        raise FileNotFoundError(f"Critical Error: Checkpoint not found at {args.state_path}")
    
    state = torch.load(args.state_path, map_location=device)
    
    # Get models (original and compressed)
    model, compressed_model = get_models(args)
    
    # Load the compressed model state with strict=False
    # The compressed model doesn't have qkv/proj/fc1/fc2 weights directly
    # They will be reconstructed from encoders/decoders later
    missing_keys, unexpected_keys = compressed_model.load_state_dict(state['model_state_dict'], strict=False)
    
    print(f"✓ Models loaded successfully")
    print(f"  -> {len(missing_keys)} keys will be reconstructed from encoders/decoders")
    
    return model, compressed_model, state

# ------------------ 2. Layer-wise Quantization ------------------

def quantize_layernorm(model, nbits=8):
    """
    Apply layer-wise quantization to LayerNorm layers.
    Instead of using per-channel min-max, uses a single scale for the entire layer.
    """
    for name, module in model.named_modules():
        if isinstance(module, nn.LayerNorm):
            # Layer-wise quantization: single scale for entire weight tensor
            w = module.weight.data
            w_min = w.min()
            w_max = w.max()
            
            # Compute single scale for the entire layer
            scale = (w_max - w_min) / (2**nbits - 1)
            zero_point = w_min
            
            # Quantize: map weights to integer range [0, 2^nbits - 1]
            w_quantized = torch.round((w - zero_point) / (scale + 1e-8))
            w_quantized = torch.clamp(w_quantized, 0, 2**nbits - 1)
            
            # Dequantize: map back to floating point
            module.weight.data = w_quantized * scale + zero_point
            module.weight.requires_grad = False
            
            # Optionally quantize bias as well
            if module.bias is not None:
                b = module.bias.data
                b_min = b.min()
                b_max = b.max()
                scale_b = (b_max - b_min) / (2**nbits - 1)
                zero_point_b = b_min
                
                b_quantized = torch.round((b - zero_point_b) / (scale_b + 1e-8))
                b_quantized = torch.clamp(b_quantized, 0, 2**nbits - 1)
                
                module.bias.data = b_quantized * scale_b + zero_point_b
                module.bias.requires_grad = False

# ------------------ 3. Validation Function ------------------
def validate(model, val_loader, device, use_amp=False):
    """
    Evaluate model accuracy on validation set.
    """
    model.eval()
    correct = 0
    total = 0
    
    print("-> Evaluating on validation set...")
    with torch.no_grad():
        for img, target in tqdm(val_loader, desc="Validation"):
            img, target = img.to(device), target.to(device)
            
            if use_amp:
                with torch.cuda.amp.autocast():
                    outputs = model(img)
            else:
                outputs = model(img)
            
            _, predicted = outputs.max(1)
            total += target.size(0)
            correct += predicted.eq(target).sum().item()
    
    accuracy = 100. * correct / total
    print(f"-> Validation Accuracy: {accuracy:.2f}% ({correct}/{total})")
    return accuracy

# ------------------ 4. Main Script ------------------
def main(args):
    seed_everything()
    device = torch.device(args.device)
    torch.cuda.set_device(args.device)
    
    # Set hidden_dim based on model type
    args.hidden_dim = 768 if 'base' in args.model_name else 384

    # Step 1: Load models and checkpoint
    model, compressed_model, state = load_models(args, device)
    model.eval()
    compressed_model.eval()

    # Step 2: Get selected layers and process model blocks
    selected_layers = get_layer_names(args)
    original_weights, input_seq_lens = process_model_blocks(
        model, compressed_model, args, selected_layers=selected_layers, skip_qkv=args.skip_qkv
    )

    # Step 3: Load encoders and decoders
    print("-> Loading encoders and decoders...")
    encoders, decoders = get_encoder_decoders(selected_layers, input_seq_lens, args)
    
    for key in encoders.keys():
        encoders[key].load_state_dict(state['encoder_states'][key])
        decoders[key].load_state_dict(state['decoder_states'][key])
        encoders[key] = encoders[key].to(device).eval()
        decoders[key] = decoders[key].to(device).eval()

    # Step 4: Reconstruct weights from encoders/decoders
    print("-> Reconstructing compressed weights...")
    decoded_weights = {}
    for key in decoders.keys():
        with torch.no_grad():
            decoded_weights[key] = decoders[key](encoders[key](original_weights[key].to(device)))
        print(f"  -> Decoded {key}: shape {decoded_weights[key].shape}")
    
    # Update compressed model with decoded weights
    print("-> Updating model weights...")
    update_model_weights(
        compressed_model, decoded_weights, 
        total_blocks=args.total_blocks, 
        selected_layers=selected_layers,
        skip_qkv=args.skip_qkv, 
        hidden_dim=args.hidden_dim
    )
    
    # Verify a sample weight was updated
    if hasattr(compressed_model, 'blocks') and len(compressed_model.blocks) > 0:
        sample_layer = compressed_model.blocks[0].attn.qkv if hasattr(compressed_model.blocks[0].attn, 'qkv') else None
        if sample_layer and hasattr(sample_layer, 'weight'):
            print(f"-> Weight check: blocks[0].attn.qkv.weight mean={sample_layer.weight.mean().item():.6f}, std={sample_layer.weight.std().item():.6f}")

    # Step 5: Dataloaders
    print(f"-> Loading {args.dataset} dataloaders...")
    if args.dataset == 'imagenet':
        _, val_loader = get_dataloaders_imagenet(args.batch_size)
    else:
        _, val_loader = get_dataloaders_cifar10(args.batch_size)

    # Step 6: Evaluate baseline accuracy (compressed model before quantization)
    print("\n" + "="*60)
    print("BASELINE MODEL (Compressed, Before LayerNorm Quantization)")
    print("="*60)
    baseline_acc = validate(compressed_model, val_loader, device, use_amp=args.mixed_precision)

    # Step 7: Apply layer-wise quantization to LayerNorm
    print("\n" + "="*60)
    print(f"APPLYING LAYER-WISE QUANTIZATION ({args.nbits}-bit)")
    print("="*60)
    quantize_layernorm(compressed_model, args.nbits)

    # Step 8: Evaluate quantized model accuracy
    print("\n" + "="*60)
    print(f"QUANTIZED MODEL ({args.nbits}-bit LayerNorm)")
    print("="*60)
    quantized_acc = validate(compressed_model, val_loader, device, use_amp=args.mixed_precision)

    # Step 9: Print summary
    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    print(f"Baseline Accuracy (Compressed):  {baseline_acc:.2f}%")
    print(f"Quantized Accuracy:              {quantized_acc:.2f}%")
    print(f"Accuracy Drop from Quantization: {baseline_acc - quantized_acc:.2f}%")
    print(f"Quantization Bits:               {args.nbits}")
    print("="*60)

    print("\n✓ Evaluation Complete.")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Evaluate Vision Transformer with LayerNorm quantization')
    parser.add_argument('--model_name', type=str, default='deit_small_patch16_224', help='Name of the Vision Transformer model')
    parser.add_argument('--dataset', type=str, default='imagenet', choices=['cifar10', 'imagenet'], help='Dataset to use')
    parser.add_argument('--total_blocks', type=int, default=12, help='Number of transformer blocks')
    parser.add_argument('--device', type=str, default='cuda:0', help='Device to use')
    parser.add_argument('--batch_size', type=int, default=128, help='Batch size for dataloader')
    parser.add_argument('--state_path', type=str, required=True, help='Path to the model checkpoint')
    parser.add_argument('--skip_qkv', action='store_true', help='Skip compressing qkv layer in MultiheadAttention')
    parser.add_argument('--rank', type=int, default=277, help='Rank for encoder-decoder')
    parser.add_argument('--nbits', type=int, default=8, help='Number of bits for LayerNorm quantization')
    parser.add_argument('--mixed_precision', action='store_true', help='Use mixed precision evaluation')
    args = parser.parse_args()
    main(args)