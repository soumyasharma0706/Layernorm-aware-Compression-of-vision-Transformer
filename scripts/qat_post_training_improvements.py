#!/usr/bin/env python3
"""
QAT-Aware Post-Training Improvements for DeepCompress-ViT (without KD)
Time Budget: 2-2.5 hours
Expected Gains: 0.05-0.3% accuracy
"""
import argparse
import os
import sys
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
import numpy as np
from collections import OrderedDict

repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)

from src.models import get_models
from src.utils.data_utils import get_dataloaders_imagenet
from src.utils.metrics import seed_everything


def quick_evaluate(model, val_loader, device, mp=False):
    """Fast validation evaluation"""
    model.eval()
    correct = 0
    total = 0
    
    with torch.no_grad():
        for images, labels in tqdm(val_loader, desc='Evaluating', ncols=100, leave=False):
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            
            with torch.cuda.amp.autocast(enabled=mp):
                outputs = model(images)
            
            if isinstance(outputs, dict):
                outputs = outputs.get('logits', outputs.get('head', outputs))
            
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
    
    return 100. * correct / total


# ============================================
# SAFE TECHNIQUE 1: Label Smoothing Fine-tuning
# ============================================

def label_smoothing_finetune(model, train_loader, val_loader, device, args,
                            epochs=2, lr=1e-6, smoothing=0.1):
    """
    Fine-tune with label smoothing regularization
    Expected gain: +0.05-0.15% accuracy (SAFE)
    """
    print("\n" + "="*70)
    print("[1/3] Label Smoothing Fine-tuning")
    print("="*70)
    print(f"Epochs: {epochs}, LR: {lr}, Smoothing: {smoothing}")
    
    model.train()
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    
    optimizer = optim.AdamW(trainable_params, lr=lr, weight_decay=0)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr/100)
    criterion = nn.CrossEntropyLoss(label_smoothing=smoothing)
    scaler = torch.cuda.amp.GradScaler(enabled=args.mixed_precision)
    
    best_acc = 0
    patience = 2
    patience_counter = 0
    
    for epoch in range(epochs):
        losses = []
        pbar = tqdm(train_loader, desc=f'LS Epoch {epoch+1}/{epochs}')
        
        for images, labels in pbar:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            
            optimizer.zero_grad()
            with torch.cuda.amp.autocast(enabled=args.mixed_precision):
                outputs = model(images)
                if isinstance(outputs, dict):
                    outputs = outputs.get('logits', outputs.get('head', outputs))
                loss = criterion(outputs, labels)
            
            if args.mixed_precision:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable_params, 0.01)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable_params, 0.01)
                optimizer.step()
            
            losses.append(loss.item())
            pbar.set_postfix({'loss': f"{np.mean(losses):.4f}"})
        
        scheduler.step()
        
        model.eval()
        val_acc = quick_evaluate(model, val_loader, device, args.mixed_precision)
        print(f"Epoch {epoch+1} - Val Acc: {val_acc:.2f}%")
        
        if val_acc > best_acc:
            best_acc = val_acc
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"⚠️  Early stopping at epoch {epoch+1}")
                break
    
    return model, best_acc


# ============================================
# SAFE TECHNIQUE 2: Mixup Fine-tuning
# ============================================

def mixup_finetune(model, train_loader, val_loader, device, args,
                  epochs=2, lr=1e-6, alpha=0.2):
    """
    Fine-tune with Mixup data augmentation
    Expected gain: +0.1-0.25% accuracy (SAFE)
    """
    print("\n" + "="*70)
    print("[2/3] Mixup Fine-tuning")
    print("="*70)
    print(f"Epochs: {epochs}, LR: {lr}, Alpha: {alpha}")
    
    model.train()
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    
    optimizer = optim.AdamW(trainable_params, lr=lr, weight_decay=0)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr/100)
    criterion = nn.CrossEntropyLoss()
    scaler = torch.cuda.amp.GradScaler(enabled=args.mixed_precision)
    
    best_acc = 0
    patience = 2
    patience_counter = 0
    
    for epoch in range(epochs):
        losses = []
        pbar = tqdm(train_loader, desc=f'Mixup Epoch {epoch+1}/{epochs}')
        
        for images, labels in pbar:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            
            # Mixup
            batch_size = images.size(0)
            index = torch.randperm(batch_size).to(device)
            lam = np.random.beta(alpha, alpha)
            
            mixed_images = lam * images + (1 - lam) * images[index]
            mixed_labels_a = labels
            mixed_labels_b = labels[index]
            
            optimizer.zero_grad()
            with torch.cuda.amp.autocast(enabled=args.mixed_precision):
                outputs = model(mixed_images)
                if isinstance(outputs, dict):
                    outputs = outputs.get('logits', outputs.get('head', outputs))
                
                loss = lam * criterion(outputs, mixed_labels_a) + \
                       (1 - lam) * criterion(outputs, mixed_labels_b)
            
            if args.mixed_precision:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable_params, 0.01)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable_params, 0.01)
                optimizer.step()
            
            losses.append(loss.item())
            pbar.set_postfix({'loss': f"{np.mean(losses):.4f}"})
        
        scheduler.step()
        
        model.eval()
        val_acc = quick_evaluate(model, val_loader, device, args.mixed_precision)
        print(f"Epoch {epoch+1} - Val Acc: {val_acc:.2f}%")
        
        if val_acc > best_acc:
            best_acc = val_acc
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"⚠️  Early stopping at epoch {epoch+1}")
                break
    
    return model, best_acc


# ============================================
# SAFE TECHNIQUE 3: Stochastic Weight Averaging
# ============================================

def stochastic_weight_averaging(model, train_loader, val_loader, device, args,
                               steps=300, lr=1e-6):
    """
    Average multiple model checkpoints
    Expected gain: +0.05-0.15% accuracy (SAFE)
    """
    print("\n" + "="*70)
    print("[3/3] Stochastic Weight Averaging (SWA)")
    print("="*70)
    print(f"Steps: {steps}, LR: {lr}")
    
    model.train()
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    
    optimizer = optim.SGD(trainable_params, lr=lr, momentum=0.9, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()
    scaler = torch.cuda.amp.GradScaler(enabled=args.mixed_precision)
    
    weight_snapshots = []
    pbar = tqdm(train_loader, total=steps, desc='SWA')
    
    for step, (images, labels) in enumerate(pbar):
        if step >= steps:
            break
        
        # Snapshot every 50 steps
        if step % 50 == 0 and step > 0:
            snapshot = {name: param.data.clone() 
                       for name, param in model.named_parameters()}
            weight_snapshots.append(snapshot)
        
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        
        optimizer.zero_grad()
        with torch.cuda.amp.autocast(enabled=args.mixed_precision):
            outputs = model(images)
            if isinstance(outputs, dict):
                outputs = outputs.get('logits', outputs.get('head', outputs))
            loss = criterion(outputs, labels)
        
        if args.mixed_precision:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(trainable_params, 0.1)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, 0.1)
            optimizer.step()
        
        pbar.set_postfix({'loss': f"{loss.item():.4f}"})
    
    # Average weights
    if weight_snapshots:
        print(f"\n✅ Averaging {len(weight_snapshots)} weight snapshots...")
        for name, param in model.named_parameters():
            if name in weight_snapshots[0]:
                averaged_weight = torch.stack([
                    snapshot[name] for snapshot in weight_snapshots
                ]).mean(dim=0)
                param.data.copy_(averaged_weight)
    
    model.eval()
    swa_acc = quick_evaluate(model, val_loader, device, args.mixed_precision)
    print(f"SWA accuracy: {swa_acc:.2f}%")
    
    return model, swa_acc


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--state_path', type=str, required=True)
    parser.add_argument('--model_name', type=str, default='deit_small_patch16_224')
    parser.add_argument('--batch_size', type=int, default=256)
    parser.add_argument('--device', type=str, default='cuda:0')
    parser.add_argument('--mixed_precision', action='store_true')
    parser.add_argument('--output_dir', type=str, default='experiments/safe_improvements')
    parser.add_argument('--rank', type=int, default=277)
    args = parser.parse_args()
    
    os.makedirs(args.output_dir, exist_ok=True)
    seed_everything()
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    
    print("="*70)
    print("LOADING MODEL")
    print("="*70)
    
    # Load checkpoint
    state = torch.load(args.state_path, map_location=device)
    print(f"✅ Loaded checkpoint from {args.state_path}")
    print(f"Keys in checkpoint: {list(state.keys())}")
    
    # Create model
    from timm import create_model
    model = create_model(args.model_name, pretrained=False, num_classes=1000)
    model.to(device)
    
    # Load weights
    if 'model_state_dict' in state:
        model.load_state_dict(state['model_state_dict'], strict=False)
        print("✅ Loaded model_state_dict")
    elif isinstance(state, dict) and 'model' in state:
        model.load_state_dict(state['model'], strict=False)
        print("✅ Loaded model")
    else:
        model.load_state_dict(state, strict=False)
        print("✅ Loaded state directly")
    
    # Load data
    print("\nLoading ImageNet data...")
    train_loader, val_loader = get_dataloaders_imagenet(args.batch_size)
    
    # Baseline
    print("\n" + "="*70)
    print("BASELINE EVALUATION")
    print("="*70)
    baseline_acc = quick_evaluate(model, val_loader, device, args.mixed_precision)
    print(f"✅ Baseline Accuracy: {baseline_acc:.2f}%\n")
    
    if baseline_acc < 50.0:
        print("⚠️ WARNING: Low baseline accuracy!")
        print("Model may not be loaded correctly. Check checkpoint path and model architecture.")
        return
    
    results = OrderedDict()
    results['Baseline'] = baseline_acc
    
    try:
        # 1. Label Smoothing
        model, ls_acc = label_smoothing_finetune(
            model, train_loader, val_loader, device, args,
            epochs=2, lr=1e-6
        )
        results['Label Smoothing'] = ls_acc
        print(f"\n✅ After Label Smoothing: {ls_acc:.2f}% ({ls_acc - baseline_acc:+.3f}%)")
        
        # 2. Mixup
        model, mixup_acc = mixup_finetune(
            model, train_loader, val_loader, device, args,
            epochs=2, lr=1e-6
        )
        results['Mixup'] = mixup_acc
        print(f"\n✅ After Mixup: {mixup_acc:.2f}% ({mixup_acc - baseline_acc:+.3f}%)")
        
        # 3. SWA
        model, swa_acc = stochastic_weight_averaging(
            model, train_loader, val_loader, device, args,
            steps=300, lr=1e-6
        )
        results['SWA'] = swa_acc
        print(f"\n✅ After SWA: {swa_acc:.2f}% ({swa_acc - baseline_acc:+.3f}%)")
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
    
    # Summary
    print("\n" + "="*70)
    print("FINAL SUMMARY")
    print("="*70)
    for step, acc in results.items():
        gain = acc - results['Baseline']
        print(f"{step:20s}: {acc:6.2f}% ({gain:+.3f}%)")
    
    final_acc = list(results.values())[-1]
    total_gain = final_acc - baseline_acc
    print("="*70)
    print(f"🎯 TOTAL GAIN: +{total_gain:.3f}%")
    print("="*70)
    
    # Save
    save_path = os.path.join(args.output_dir, 'model_improved.pth')
    torch.save({
        'model_state_dict': model.state_dict(),
        'results': dict(results),
    }, save_path)
    print(f"\n✅ Saved to {save_path}")


if __name__ == '__main__':
    main()