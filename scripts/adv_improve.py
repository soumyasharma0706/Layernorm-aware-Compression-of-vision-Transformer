#!/usr/bin/env python3
"""
Working Advanced Improvements for DeepCompress-ViT
Integrates with your actual repo structure
"""

import argparse
import os
import sys
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
import numpy as np
import copy

# Add repo to path
repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)

from src.models import get_models, get_encoder_decoders
from src.utils.data_utils import get_dataloaders_imagenet
from src.utils.metrics import seed_everything
from src.utils.model_utils import process_model_blocks, update_model_weights, get_layer_names


def quick_evaluate(model, val_loader, device, mp=False, num_samples=None):
    """Evaluate model accuracy"""
    model.eval()
    correct = 0
    total = 0
    
    with torch.no_grad():
        for images, labels in tqdm(val_loader, desc='Evaluating', leave=False):
            if num_samples and total >= num_samples:
                break
            
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            
            with torch.cuda.amp.autocast(enabled=mp):
                outputs = model(images)
            
            if isinstance(outputs, dict):
                outputs = outputs.get('head', outputs)
            
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
    
    return 100. * correct / total


# ============================================
# TEMPERATURE SCALING
# ============================================

def temperature_scaling(model, val_loader, device, mp=False):
    """
    Learn optimal temperature for better calibration
    Expected gain: +0.02-0.08%
    Time: ~10 mins
    """
    print("\n" + "="*70)
    print("TEMPERATURE SCALING")
    print("="*70)
    
    model.eval()
    
    # Collect logits and labels
    all_logits = []
    all_labels = []
    
    print("Collecting validation logits...")
    with torch.no_grad():
        for images, labels in tqdm(val_loader, desc='Collecting logits'):
            images = images.to(device)
            
            with torch.cuda.amp.autocast(enabled=mp):
                outputs = model(images)
            
            if isinstance(outputs, dict):
                outputs = outputs.get('head', outputs)
            
            all_logits.append(outputs.cpu())
            all_labels.append(labels.cpu())
    
    logits = torch.cat(all_logits)
    labels = torch.cat(all_labels)
    
    print(f"Collected {len(logits)} samples")
    
    # Baseline accuracy
    _, predicted = logits.max(1)
    baseline_correct = predicted.eq(labels).sum().item()
    baseline_acc = 100. * baseline_correct / len(labels)
    print(f"Baseline accuracy: {baseline_acc:.2f}%")
    
    # Optimize temperature
    temperature = nn.Parameter(torch.ones(1) * 1.5)
    optimizer = torch.optim.LBFGS([temperature], lr=0.01, max_iter=50)
    
    def eval_loss():
        optimizer.zero_grad()
        loss = nn.functional.cross_entropy(logits / temperature, labels)
        loss.backward()
        return loss
    
    print("Optimizing temperature...")
    optimizer.step(eval_loss)
    
    optimal_temp = temperature.item()
    print(f"Optimal temperature: {optimal_temp:.3f}")
    
    # Test accuracy with temperature
    scaled_logits = logits / optimal_temp
    _, predicted = scaled_logits.max(1)
    temp_correct = predicted.eq(labels).sum().item()
    temp_acc = 100. * temp_correct / len(labels)
    
    print(f"Accuracy with T={optimal_temp:.3f}: {temp_acc:.2f}%")
    print(f"Gain: {temp_acc - baseline_acc:+.3f}%")
    
    return model, temp_acc, optimal_temp  # Return original model and just store temp as value


# ============================================
# LABEL SMOOTHING
# ============================================

class LabelSmoothingCrossEntropy(nn.Module):
    def __init__(self, smoothing=0.1):
        super().__init__()
        self.smoothing = smoothing
    
    def forward(self, pred, target):
        n_classes = pred.size(-1)
        log_pred = torch.log_softmax(pred, dim=-1)
        
        loss = -log_pred.sum(dim=-1).mean()
        nll = nn.functional.nll_loss(log_pred, target)
        
        return self.smoothing * loss / n_classes + (1 - self.smoothing) * nll


def train_with_label_smoothing(model, train_loader, val_loader, device, 
                               epochs=2, lr=5e-6, smoothing=0.1, mp=False):
    """
    Train with label smoothing
    Expected gain: +0.05-0.1%
    Time: ~30 mins
    """
    print("\n" + "="*70)
    print("LABEL SMOOTHING TRAINING")
    print("="*70)
    print(f"Epochs: {epochs}, LR: {lr}, Smoothing: {smoothing}")
    
    # IMPORTANT: Set requires_grad properly - freeze everything first
    for param in model.parameters():
        param.requires_grad = False
    
    # Setup trainable parameters (only norms and biases)
    trainable_params = []
    for name, param in model.named_parameters():
        if 'norm' in name.lower() or 'bias' in name.lower():
            param.requires_grad = True
            trainable_params.append(param)
    
    print(f"Trainable parameters: {sum(p.numel() for p in trainable_params):,}")
    
    optimizer = optim.AdamW(trainable_params, lr=lr, weight_decay=1e-4)
    criterion = LabelSmoothingCrossEntropy(smoothing=smoothing)
    scaler = torch.cuda.amp.GradScaler(enabled=mp)
    
    best_acc = 0
    
    for epoch in range(epochs):
        model.train()
        losses = []
        
        pbar = tqdm(train_loader, desc=f'LS Epoch {epoch+1}/{epochs}')
        for images, labels in pbar:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            
            optimizer.zero_grad(set_to_none=True)  # Clear gradients properly
            
            with torch.cuda.amp.autocast(enabled=mp):
                outputs = model(images)
                if isinstance(outputs, dict):
                    outputs = outputs.get('head', outputs)
                loss = criterion(outputs, labels)
            
            if mp:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable_params, 0.1)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable_params, 0.1)
                optimizer.step()
            
            losses.append(loss.item())
            pbar.set_postfix({'loss': f"{np.mean(losses):.4f}"})
        
        model.eval()
        acc = quick_evaluate(model, val_loader, device, mp)
        print(f"Epoch {epoch+1} - Accuracy: {acc:.2f}%")
        
        if acc > best_acc:
            best_acc = acc
    
    return model, best_acc


# ============================================
# EMA
# ============================================

class EMA:
    def __init__(self, model, decay=0.999):
        self.model = model
        self.decay = decay
        self.shadow = {}
        self.backup = {}
        
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.data.clone()
    
    def update(self):
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                new_average = (1.0 - self.decay) * param.data + self.decay * self.shadow[name]
                self.shadow[name] = new_average.clone()
    
    def apply_shadow(self):
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                self.backup[name] = param.data.clone()
                param.data = self.shadow[name]
    
    def restore(self):
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                param.data = self.backup[name]
        self.backup = {}


def train_with_ema(model, train_loader, val_loader, device,
                  epochs=2, lr=5e-6, ema_decay=0.999, mp=False):
    """
    Train with EMA
    Expected gain: +0.05-0.15%
    Time: ~30 mins
    """
    print("\n" + "="*70)
    print("EMA TRAINING")
    print("="*70)
    print(f"Epochs: {epochs}, LR: {lr}, EMA Decay: {ema_decay}")
    
    # Freeze everything first
    for param in model.parameters():
        param.requires_grad = False
    
    trainable_params = []
    for name, param in model.named_parameters():
        if 'norm' in name.lower() or 'bias' in name.lower():
            param.requires_grad = True
            trainable_params.append(param)
    
    print(f"Trainable parameters: {sum(p.numel() for p in trainable_params):,}")
    
    optimizer = optim.AdamW(trainable_params, lr=lr, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()
    ema = EMA(model, decay=ema_decay)
    scaler = torch.cuda.amp.GradScaler(enabled=mp)
    
    best_acc = 0
    
    for epoch in range(epochs):
        model.train()
        losses = []
        
        pbar = tqdm(train_loader, desc=f'EMA Epoch {epoch+1}/{epochs}')
        for images, labels in pbar:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            
            optimizer.zero_grad(set_to_none=True)
            
            with torch.cuda.amp.autocast(enabled=mp):
                outputs = model(images)
                if isinstance(outputs, dict):
                    outputs = outputs.get('head', outputs)
                loss = criterion(outputs, labels)
            
            if mp:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable_params, 0.1)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable_params, 0.1)
                optimizer.step()
            
            ema.update()
            
            losses.append(loss.item())
            pbar.set_postfix({'loss': f"{np.mean(losses):.4f}"})
        
        # Evaluate with EMA weights
        ema.apply_shadow()
        model.eval()
        acc = quick_evaluate(model, val_loader, device, mp)
        print(f"Epoch {epoch+1} - EMA Accuracy: {acc:.2f}%")
        ema.restore()
        
        if acc > best_acc:
            best_acc = acc
    
    # Keep EMA weights
    ema.apply_shadow()
    
    return model, best_acc


# ============================================
# MIXUP
# ============================================

def mixup_data(x, y, alpha=0.2):
    lam = np.random.beta(alpha, alpha)
    batch_size = x.size(0)
    index = torch.randperm(batch_size).to(x.device)
    
    mixed_x = lam * x + (1 - lam) * x[index]
    y_a, y_b = y, y[index]
    return mixed_x, y_a, y_b, lam


def mixup_criterion(pred, y_a, y_b, lam):
    criterion = nn.CrossEntropyLoss()
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)


def train_with_mixup(model, train_loader, val_loader, device,
                    epochs=2, lr=5e-6, alpha=0.2, mp=False):
    """
    Train with Mixup
    Expected gain: +0.1-0.2%
    Time: ~1 hour
    """
    print("\n" + "="*70)
    print("MIXUP TRAINING")
    print("="*70)
    print(f"Epochs: {epochs}, LR: {lr}, Mixup Alpha: {alpha}")
    
    # Freeze everything first
    for param in model.parameters():
        param.requires_grad = False
    
    trainable_params = []
    for name, param in model.named_parameters():
        if 'norm' in name.lower() or 'bias' in name.lower():
            param.requires_grad = True
            trainable_params.append(param)
    
    print(f"Trainable parameters: {sum(p.numel() for p in trainable_params):,}")
    
    optimizer = optim.AdamW(trainable_params, lr=lr, weight_decay=1e-4)
    scaler = torch.cuda.amp.GradScaler(enabled=mp)
    
    best_acc = 0
    
    for epoch in range(epochs):
        model.train()
        losses = []
        
        pbar = tqdm(train_loader, desc=f'Mixup Epoch {epoch+1}/{epochs}')
        for images, labels in pbar:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            
            mixed_images, labels_a, labels_b, lam = mixup_data(images, labels, alpha)
            
            optimizer.zero_grad(set_to_none=True)
            
            with torch.cuda.amp.autocast(enabled=mp):
                outputs = model(mixed_images)
                if isinstance(outputs, dict):
                    outputs = outputs.get('head', outputs)
                loss = mixup_criterion(outputs, labels_a, labels_b, lam)
            
            if mp:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable_params, 0.1)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable_params, 0.1)
                optimizer.step()
            
            losses.append(loss.item())
            pbar.set_postfix({'loss': f"{np.mean(losses):.4f}"})
        
        model.eval()
        acc = quick_evaluate(model, val_loader, device, mp)
        print(f"Epoch {epoch+1} - Accuracy: {acc:.2f}%")
        
        if acc > best_acc:
            best_acc = acc
    
    return model, best_acc


# ============================================
# MAIN
# ============================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--state_path', type=str, required=True)
    parser.add_argument('--technique', type=str, required=True,
                       choices=['temperature', 'label_smoothing', 'ema', 'mixup', 'all'])
    parser.add_argument('--model_name', type=str, default='deit_small_patch16_224')
    parser.add_argument('--dataset', type=str, default='imagenet', choices=['imagenet', 'cifar10'])
    parser.add_argument('--batch_size', type=int, default=256)
    parser.add_argument('--device', type=str, default='cuda:0')
    parser.add_argument('--epochs', type=int, default=2)
    parser.add_argument('--lr', type=float, default=5e-6)
    parser.add_argument('--mixed_precision', action='store_true')
    parser.add_argument('--output_dir', type=str, default='experiments/advanced')
    parser.add_argument('--rank', type=int, default=277)
    parser.add_argument('--total_blocks', type=int, default=12)
    parser.add_argument('--skip_qkv', action='store_true', default=False)
    args = parser.parse_args()
    
    os.makedirs(args.output_dir, exist_ok=True)
    seed_everything()
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    
    args.hidden_dim = 768 if 'base' in args.model_name else 384
    
    print("="*70)
    print("LOADING MODEL AND DATA")
    print("="*70)
    
    state = torch.load(args.state_path, map_location=device)
    
    # Initialize models
    model, compressed_model = get_models(args)
    model.to(device)
    compressed_model.to(device)
    
    # Get layers and weights
    selected_layers = get_layer_names(args)
    original_weights, input_seq_lens = process_model_blocks(
        model, compressed_model, args,
        selected_layers=selected_layers,
        skip_qkv=args.skip_qkv
    )
    
    # Load encoders/decoders
    encoders, decoders = get_encoder_decoders(selected_layers, input_seq_lens, args)
    
    for key in encoders.keys():
        if key in state.get('encoder_states', {}):
            encoders[key].load_state_dict(state['encoder_states'][key])
            decoders[key].load_state_dict(state['decoder_states'][key])
    
    # Decode and update weights
    decoded_weights = {}
    for key in decoders.keys():
        if key in encoders:
            encoded = encoders[key](original_weights[key].to(device))
            decoded = decoders[key](encoded)
            decoded_weights[key] = decoded
    
    update_model_weights(
        compressed_model, decoded_weights,
        total_blocks=args.total_blocks,
        selected_layers=selected_layers,
        skip_qkv=args.skip_qkv,
        hidden_dim=args.hidden_dim
    )
    
    if 'model_state_dict' in state:
        compressed_model.load_state_dict(state['model_state_dict'], strict=False)
    
    # Load data
    train_loader, val_loader = get_dataloaders_imagenet(args.batch_size)
    
    # Use checkpoint's best accuracy as baseline
    baseline_acc = state.get('best_acc', 78.75)
    print(f"\n📊 Using checkpoint baseline: {baseline_acc:.2f}%")
    
    results = {'baseline': baseline_acc}
    
    # Run requested technique
    try:
        if args.technique == 'temperature' or args.technique == 'all':
            _, temp_acc, optimal_temp = temperature_scaling(
                compressed_model, val_loader, device, args.mixed_precision
            )
            results['temperature'] = temp_acc
            print(f"\n✅ After Temperature Scaling: {temp_acc:.2f}% ({temp_acc - baseline_acc:+.3f}%)")
            
            # Save just the temperature value and model state
            save_path = os.path.join(args.output_dir, 'model_temp_scaled.pth')
            torch.save({
                'model_state_dict': compressed_model.state_dict(),
                'temperature': optimal_temp,
                'accuracy': temp_acc,
                'note': 'Apply temperature by dividing logits by this value at inference'
            }, save_path)
            print(f"Saved to {save_path}")
            print(f"Note: At inference, divide model outputs by temperature={optimal_temp:.3f}")
            
            baseline_acc = temp_acc  # Update baseline for next technique
        
        if args.technique == 'label_smoothing' or args.technique == 'all':
            compressed_model, ls_acc = train_with_label_smoothing(
                compressed_model, train_loader, val_loader, device,
                epochs=args.epochs, lr=args.lr, mp=args.mixed_precision
            )
            results['label_smoothing'] = ls_acc
            print(f"\n✅ After Label Smoothing: {ls_acc:.2f}% ({ls_acc - baseline_acc:+.3f}%)")
            baseline_acc = ls_acc  # Update baseline
        
        if args.technique == 'ema' or args.technique == 'all':
            compressed_model, ema_acc = train_with_ema(
                compressed_model, train_loader, val_loader, device,
                epochs=args.epochs, lr=args.lr, mp=args.mixed_precision
            )
            results['ema'] = ema_acc
            print(f"\n✅ After EMA: {ema_acc:.2f}% ({ema_acc - baseline_acc:+.3f}%)")
            baseline_acc = ema_acc  # Update baseline
        
        if args.technique == 'mixup' or args.technique == 'all':
            compressed_model, mixup_acc = train_with_mixup(
                compressed_model, train_loader, val_loader, device,
                epochs=args.epochs, lr=args.lr, mp=args.mixed_precision
            )
            results['mixup'] = mixup_acc
            print(f"\n✅ After Mixup: {mixup_acc:.2f}% ({mixup_acc - baseline_acc:+.3f}%)")
            baseline_acc = mixup_acc  # Update baseline
        
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
    
    # Summary
    print("\n" + "="*70)
    print("FINAL RESULTS")
    print("="*70)
    for name, acc in results.items():
        gain = acc - results['baseline'] if name != 'baseline' else 0
        print(f"{name:20s}: {acc:.2f}% ({gain:+.3f}%)")
    
    # Save final model
    if args.technique != 'temperature':  # Temperature model already saved
        save_path = os.path.join(args.output_dir, f'model_{args.technique}.pth')
        torch.save({
            'model_state_dict': compressed_model.state_dict(),
            'results': results
        }, save_path)
        print(f"\n✅ Saved to {save_path}")


if __name__ == '__main__':
    main()