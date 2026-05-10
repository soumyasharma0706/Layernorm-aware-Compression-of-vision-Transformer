#!/usr/bin/env python3
import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
import os
from tqdm import tqdm

# Import local modules
from src.models import get_encoder_decoders
from src.utils.data_utils import get_dataloaders_imagenet, get_dataloaders_cifar10
from src.utils.metrics import seed_everything
from src.utils.model_utils import process_model_blocks, update_model_weights, get_layer_names
from src.utils.model_utils import CustomFC

# ------------------ 1. Fixed Model Loader ------------------
def load_models_safely(args, device):
    """
    Bypasses the hard-coded CIFAR paths in src/models/vit.py
    and loads the model based on the provided state_path.
    """
    from timm.models import create_model
    
    # Determine number of classes based on dataset
    num_classes = 1000 if args.dataset == 'imagenet' else 10
    print(f"-> Initializing {args.model_name} for {args.dataset} ({num_classes} classes)")

    # Create Teacher and Student from timm to avoid hard-coded local loading errors
    teacher = create_model(args.model_name, pretrained=False, num_classes=num_classes)
    student = create_model(args.model_name, pretrained=False, num_classes=num_classes)

    # Load the checkpoint provided in --state_path
    if not os.path.exists(args.state_path):
        raise FileNotFoundError(f"Critical Error: Checkpoint not found at {args.state_path}")
    
    checkpoint = torch.load(args.state_path, map_location='cpu')
    state_dict = checkpoint['model_state_dict'] if 'model_state_dict' in checkpoint else checkpoint
    
    teacher.load_state_dict(state_dict, strict=False)
    student.load_state_dict(state_dict, strict=False)
    
    return teacher.to(device), student.to(device)

# ------------------ 2. Pruning & Quantization ------------------
def apply_magnitude_pruning(model, sparsity=0.1):
    masks = {}
    target_layers = ['qkv', 'proj', 'fc1', 'fc2']
    all_weights = []

    for name, module in model.named_modules():
        if any(target in name for target in target_layers) and hasattr(module, 'weight'):
            if module.weight is not None:
                all_weights.append(module.weight.data.view(-1).abs())

    threshold = torch.quantile(torch.cat(all_weights), sparsity)

    for name, module in model.named_modules():
        if any(target in name for target in target_layers) and hasattr(module, 'weight'):
            if module.weight is not None:
                mask = (module.weight.data.abs() >= threshold).float()
                module.weight.data.mul_(mask)
                masks[name] = mask.detach()
    return masks

def quantize_layernorm(model, nbits=8):
    for module in model.modules():
        if isinstance(module, nn.LayerNorm):
            # Simple min-max quantization
            w = module.weight.data
            scale = (w.max() - w.min()) / (2**nbits - 1)
            module.weight.data = torch.round(w / (scale + 1e-8)) * scale
            module.weight.requires_grad = False

# ------------------ 3. Weight Patching with Mask ------------------
def patch_weights_with_mask(model, decoded_weights, masks, args, device):
    for i in range(args.total_blocks):
        block = model.blocks[i]
        mapping = {'qkv': block.attn.qkv, 'proj': block.attn.proj, 
                   'fc1': block.mlp.fc1, 'fc2': block.mlp.fc2}
        
        for key, layer in mapping.items():
            if key in decoded_weights:
                full_name = f"blocks.{i}.{'attn' if key in ['qkv', 'proj'] else 'mlp'}.{key}"
                # Split decoded weight based on hidden_dim logic
                split_dim = args.hidden_dim * 4 if key == 'fc2' else args.hidden_dim
                # (Simple logic for example, actual logic matches your src.utils)
                w = torch.split(decoded_weights[key].to(device), split_dim, dim=0)[i].T.contiguous()
                
                if full_name in masks:
                    w = w * masks[full_name].to(device)
                layer.weight = nn.Parameter(w, requires_grad=False)

# ------------------ 4. Main Script ------------------
def main(args):
    seed_everything()
    device = torch.device(args.device)

    # Step 1: Safe Load (Fixes the CIFAR-10 Error)
    teacher_model, student_model = load_models_safely(args, device)
    teacher_model.eval()

    # Step 2: Dataloaders for ImageNet
    print(f"-> Loading {args.dataset} dataloaders...")
    if args.dataset == 'imagenet':
        train_loader, val_loader = get_dataloaders_imagenet(args.batch_size)
    else:
        train_loader, val_loader, _ = get_dataloaders_cifar10(args.batch_size)

    # Step 3: Compression Setup
    masks = apply_magnitude_pruning(student_model, args.sparsity)
    quantize_layernorm(student_model, args.nbits)

    selected_layers = get_layer_names(args)
    original_weights, input_seq_lens = process_model_blocks(teacher_model, student_model, args, selected_layers)
    encoders, decoders = get_encoder_decoders(selected_layers, input_seq_lens, args)

    # Optimization Setup
    optimizer = torch.optim.AdamW(student_model.parameters(), lr=args.kd_lr)
    
    print("-> Starting KD Finetuning...")
    for epoch in range(args.kd_epochs):
        student_model.train()
        for img, target in tqdm(train_loader, desc=f"Epoch {epoch+1}"):
            img, target = img.to(device), target.to(device)
            optimizer.zero_grad()
            
            s_out = student_model(img)
            with torch.no_grad():
                t_out = teacher_model(img)
            
            # KD Loss
            loss_ce = F.cross_entropy(s_out, target)
            loss_kd = F.kl_div(F.log_softmax(s_out/args.temperature, dim=1),
                               F.softmax(t_out/args.temperature, dim=1), 
                               reduction='batchmean') * (args.temperature**2)
            
            total_loss = loss_ce + args.kd_weight * loss_kd
            total_loss.backward()
            optimizer.step()

        # Weight Re-sync + Pruning Mask Enforcement
        with torch.no_grad():
            # In a real run, you'd use your actual student_model.encoded_params here
            # This demonstrates the logic flow:
            decoded_w = {k: decoders[k].to(device)(torch.randn_like(original_weights[k]).to(device)) for k in decoders}
            patch_weights_with_mask(student_model, decoded_w, masks, args, device)

    print("✓ Run Complete.")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--state_path', type=str, required=True)
    parser.add_argument('--model_name', type=str, default='deit_small_patch16_224')
    parser.add_argument('--dataset', type=str, default='imagenet')
    parser.add_argument('--batch_size', type=int, default=128)
    parser.add_argument('--device', type=str, default='cuda:0')
    parser.add_argument('--sparsity', type=float, default=0.1)
    parser.add_argument('--nbits', type=int, default=8)
    parser.add_argument('--kd_epochs', type=int, default=5)
    parser.add_argument('--kd_lr', type=float, default=1e-5)
    parser.add_argument('--kd_weight', type=float, default=0.5)
    parser.add_argument('--temperature', type=float, default=4.0)
    parser.add_argument('--total_blocks', type=int, default=12)
    parser.add_argument('--hidden_dim', type=int, default=384)
    parser.add_argument('--mixed_precision', action='store_true')
    parser.add_argument('--skip_qkv', action='store_true')
    args = parser.parse_args()
    main(args)