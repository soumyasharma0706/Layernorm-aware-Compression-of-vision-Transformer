#!/usr/bin/env python3
"""
KD finetune script (derived from prune_encoded_weights.py).
This version removes pruning and only performs knowledge-distillation finetuning
of the compressed (student) model on ImageNet using the original uncompressed
model as teacher (optional).

Usage example:
  python scripts/kd_finetune.py \
    --state_path saved_models/small_rank_277/deit_small_patch16_224.pth \
    --model_name deit_small_patch16_224 \
    --use_teacher \
    --data_path /mnt/imagenet \
    --batch_size 256 \
    --kd_epochs 3 \
    --lr 5e-5 \
    --kd_weight 0.5 \
    --temperature 4.0 \
    --output_dir experiments/kd_finetune
"""
import argparse
import os
import sys
import torch
import torch.nn as nn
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

from src.models import get_models
from src.utils.data_utils import get_dataloaders_imagenet
from src.utils.metrics import seed_everything, evaluate_new_mixed


def finetune_model_with_kd(model, train_loader, val_loader, device,
                           epochs=1, lr=1e-4, wd=1e-4,
                           teacher=None, mp=False, ce_weight=1.0, kd_weight=0.5, temperature=4.0):
    """
    KD finetune loop for ImageNet.
    Returns: finetuned model, epoch_accs, epoch_losses, epoch_ce_losses, epoch_kd_losses
    """
    model.to(device)
    if teacher is not None:
        teacher.to(device)
        teacher.eval()

    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs), eta_min=1e-6)
    scaler = torch.cuda.amp.GradScaler(enabled=mp)

    epoch_accs = []
    epoch_losses = []
    epoch_ce_losses = []
    epoch_kd_losses = []

    criterion_ce = nn.CrossEntropyLoss()

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        running_ce = 0.0
        running_kd = 0.0
        n = 0
        pbar = tqdm(train_loader, desc=f"KD epoch {epoch+1}/{epochs}", ncols=120)
        for imgs, targets in pbar:
            imgs = imgs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            optimizer.zero_grad()
            with torch.cuda.amp.autocast(enabled=mp):
                s_logits = model(imgs)
                ce_loss = criterion_ce(s_logits, targets)
                if teacher is not None:
                    with torch.no_grad():
                        t_logits = teacher(imgs)
                    s_log_soft = nn.functional.log_softmax(s_logits / temperature, dim=1)
                    t_soft = nn.functional.softmax(t_logits / temperature, dim=1)
                    kd_loss = nn.functional.kl_div(s_log_soft, t_soft, reduction='batchmean') * (temperature * temperature)
                    loss = ce_weight * ce_loss + kd_weight * kd_loss
                else:
                    kd_loss = torch.tensor(0.0, device=imgs.device)
                    loss = ce_loss

            if mp:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()

            running_loss += float(loss.item()) * imgs.size(0)
            running_ce += float(ce_loss.item()) * imgs.size(0)
            running_kd += float(kd_loss.item()) * imgs.size(0)
            n += imgs.size(0)

            pbar.set_postfix(total=f"{running_loss / n:.4f}", CE=f"{running_ce / n:.4f}", KD=f"{running_kd / n:.4f}")

        scheduler.step()
        avg_loss = running_loss / n
        avg_ce = running_ce / n
        avg_kd = running_kd / n if teacher is not None else 0.0

        val_acc = evaluate_new_mixed(val_loader, model, iters=-1, mp=mp)

        epoch_accs.append(val_acc)
        epoch_losses.append(avg_loss)
        epoch_ce_losses.append(avg_ce)
        epoch_kd_losses.append(avg_kd)

        print(f"Epoch {epoch+1} - Val Acc: {val_acc:.2f}% | Loss: {avg_loss:.4f} | CE: {avg_ce:.4f} | KD: {avg_kd:.4f}")

    return model, epoch_accs, epoch_losses, epoch_ce_losses, epoch_kd_losses


def plot_training_metrics(all_step_accs, all_step_losses, all_step_ce_losses, all_step_kd_losses, output_dir):
    """Plot training metrics across epochs."""
    os.makedirs(output_dir, exist_ok=True)
    # flatten lists (single step)
    all_accs = [a for step in all_step_accs for a in step]
    all_losses = [l for step in all_step_losses for l in step]
    all_ce = [c for step in all_step_ce_losses for c in step]
    all_kd = [k for step in all_step_kd_losses for k in step]
    epochs = list(range(1, len(all_accs) + 1))

    plt.figure(figsize=(10, 6))
    plt.plot(epochs, all_accs, marker='o')
    plt.title('Validation Accuracy per Epoch')
    plt.xlabel('Epoch')
    plt.ylabel('Val Accuracy (%)')
    plt.grid(True)
    plt.savefig(os.path.join(output_dir, 'val_accuracy.png'), dpi=200)
    plt.close()

    plt.figure(figsize=(10, 6))
    plt.plot(epochs, all_losses, marker='o', label='Total')
    plt.plot(epochs, all_ce, marker='x', label='CE')
    if any(all_kd):
        plt.plot(epochs, all_kd, marker='v', label='KD')
    plt.title('Loss per Epoch')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(output_dir, 'losses.png'), dpi=200)
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--state_path', type=str, required=True, help='Compressed model checkpoint path')
    parser.add_argument('--model_name', type=str, default='deit_small_patch16_224')
    parser.add_argument('--data_path', type=str, required=True, help='ImageNet root (contains train/ val)')
    parser.add_argument('--dataset', type=str, default='imagenet', choices=['imagenet', 'cifar10'],
                        help='Dataset to use (default: imagenet)')
    parser.add_argument('--batch_size', type=int, default=256)
    parser.add_argument('--device', type=str, default='cuda:0')
    parser.add_argument('--kd_epochs', type=int, default=3)
    parser.add_argument('--lr', type=float, default=5e-5)
    parser.add_argument('--wd', type=float, default=1e-4)
    parser.add_argument('--kd_weight', type=float, default=0.5)
    parser.add_argument('--temperature', type=float, default=4.0)
    parser.add_argument('--ce_weight', type=float, default=1.0)
    parser.add_argument('--mixed_precision', action='store_true')
    parser.add_argument('--use_teacher', action='store_true', help='Use original uncompressed model as teacher')
    parser.add_argument('--output_dir', type=str, default=None)
    args = parser.parse_args()

    # sanity check: ensure checkpoint exists
    if not os.path.isfile(args.state_path):
        raise SystemExit(f"Checkpoint not found: {args.state_path}\nProvide a valid --state_path or place the file there.")

    seed_everything()
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')

    # load checkpoint
    state = torch.load(args.state_path, map_location='cpu')
    if args.output_dir is None:
        args.output_dir = os.path.dirname(args.state_path)
    os.makedirs(args.output_dir, exist_ok=True)

    # get models: returns (original_uncompressed_model, compressed_model)
    model, compressed_model = get_models(args)

    # load compressed (student) weights into compressed_model
    try:
        compressed_model.load_state_dict(state.get('model_state_dict', state), strict=False)
        print("Loaded compressed model state.")
    except Exception as e:
        print(f"Warning loading compressed model state: {e}")

    # optionally prepare teacher
    teacher = None
    if args.use_teacher:
        teacher = model
        if 'model_state_dict' in state:
            try:
                teacher.load_state_dict(state['model_state_dict'], strict=False)
                print("Loaded teacher weights from checkpoint state.")
            except Exception:
                print("Teacher weights not loaded from checkpoint; using model init state.")
        teacher.eval()

    # dataloaders: get_dataloaders_imagenet expects positional batch size only
    train_loader, val_loader = get_dataloaders_imagenet(args.batch_size)

    # move student to device
    compressed_model.to(device)
    if teacher is not None:
        teacher.to(device)

    # evaluate both before KD finetune
    try:
        if teacher is not None:
            teacher_acc = evaluate_new_mixed(val_loader, teacher, iters=-1, mp=args.mixed_precision)
            print(f"Initial teacher validation accuracy: {teacher_acc:.2f}%")
        else:
            print("No teacher provided; skipping teacher evaluation.")

        student_acc = evaluate_new_mixed(val_loader, compressed_model, iters=-1, mp=args.mixed_precision)
        print(f"Initial student (compressed) validation accuracy: {student_acc:.2f}%")
    except Exception as e:
        print(f"Warning: evaluation failed before KD finetune: {e}")

    # KD finetune
    print("Starting KD finetune...")
    finetuned_model, epoch_accs, epoch_losses, epoch_ce_losses, epoch_kd_losses = finetune_model_with_kd(
        compressed_model, train_loader, val_loader, device,
        epochs=args.kd_epochs, lr=args.lr, wd=args.wd,
        teacher=teacher, mp=args.mixed_precision,
        ce_weight=args.ce_weight, kd_weight=args.kd_weight, temperature=args.temperature
    )

    # Save finetuned model and metrics
    out_path = os.path.join(args.output_dir, os.path.splitext(os.path.basename(args.state_path))[0] + "_kd_finetuned.pth")
    save_dict = {
        'model_state_dict': finetuned_model.state_dict(),
        'epoch_accs': epoch_accs,
        'epoch_losses': epoch_losses,
        'epoch_ce_losses': epoch_ce_losses,
        'epoch_kd_losses': epoch_kd_losses,
    }
    torch.save(save_dict, out_path)
    print(f"Saved finetuned model to {out_path}")

    # Plot metrics
    plot_training_metrics([epoch_accs], [epoch_losses], [epoch_ce_losses], [epoch_kd_losses], args.output_dir)
    print(f"Saved plots to {args.output_dir}")


if __name__ == '__main__':
    main()