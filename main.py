import os
import timm
import torch
import argparse
from tqdm import tqdm

from src.models import get_models, get_encoder_decoders
from src.utils import (
    seed_everything, 
    get_dataloaders_imagenet, 
    get_layer_names, 
    create_optimizer_scheduler, 
    process_model_blocks, 
    analyze_parameter_storage
)
from src.training import initial_fit, train
import wandb


def main(args):
    # ---------------------------
    # ✅ Setup
    # ---------------------------
    seed_everything()
    os.makedirs(f'saved_models/{args.base_dir}', exist_ok=True)
    torch.cuda.set_device(args.device)

    args.hidden_dim = 768 if 'base' in args.model_name else 384
    print(f"Hidden dim: {args.hidden_dim}")

    # ---------------------------
    # ✅ Load and prepare model
    # ---------------------------
    original_model, model_copy = get_models(args)
    selected_layers = get_layer_names(args)

    # Extract original weights and sequence lengths
    original_weights, input_seq_lens = process_model_blocks(
        original_model, model_copy, args, selected_layers=selected_layers, skip_qkv=args.skip_qkv
    )

    # ---------------------------
    # ✅ Data
    # ---------------------------
    train_loader, val_loader = get_dataloaders_imagenet(args.batch_size)

    # ---------------------------
    # ✅ Build Encoder–Decoder Pairs
    # ---------------------------
    encoders, decoders = get_encoder_decoders(selected_layers, input_seq_lens, args)
    print("Original Weights:", original_weights.keys())
    print("Encoders:", encoders)
    print("Decoders:", decoders)

    analyze_parameter_storage(model_copy, encoders, decoders, original_weights, args)

    # ---------------------------
    # ✅ Initial fit (autoencoder warm-up)
    # ---------------------------
    print("Starting initial fit...")
    initial_fit(encoders, decoders, original_weights, model_copy, args)

    # ---------------------------
    # ✅ Create Optimizer + Scheduler
    # ---------------------------
    optimizer, scheduler, optimizer_finetune, scheduler_finetune = create_optimizer_scheduler(
        model_copy, encoders, decoders, args
    )

    # ---------------------------
    # ✅ (Optional) Distillation Model
    # ---------------------------
    if args.distilled_model:
        del original_model
        torch.cuda.empty_cache()
        distilled_name = 'deit_small_distilled_patch16_224' if 'small' in args.model_name else 'deit_base_distilled_patch16_224'
        original_model = timm.create_model(distilled_name, pretrained=True)
        original_model.to(args.device)

    # ---------------------------
    # ✅ WandB Initialization
    # ---------------------------
    if args.use_wandb:
        wandb.init(
            project=args.wandb_project,
            entity=args.wandb_entity,
            config=vars(args),
            name=f"{args.model_name}_rank{args.rank}_prune{args.prune_threshold}"
        )

    # ---------------------------
    # ✅ Train
    # ---------------------------
    best_acc = train(
        encoders, decoders, original_weights,
        original_model, model_copy,
        train_loader, val_loader,
        optimizer, scheduler,
        optimizer_finetune, scheduler_finetune,
        selected_layers, args
    )

    # ---------------------------
    # ✅ Logging and Cleanup
    # ---------------------------
    print(f"Best Accuracy: {best_acc:.2f}%")
    if args.use_wandb:
        wandb.log({"best_val_acc": best_acc})
        wandb.finish()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Train Vision Transformer with weight compression')

    # ---------------------------
    # Model and Dataset
    # ---------------------------
    parser.add_argument('--model_name', type=str, default='deit_small_patch16_224', help='Name of the Vision Transformer model')
    parser.add_argument('--dataset', type=str, default='imagenet', choices=['cifar10', 'imagenet'], help='Dataset to use for training')
    parser.add_argument('--device', type=str, default='cuda:0', help='Device to use for training')
    parser.add_argument('--batch_size', type=int, default=256, help='Batch size for ImageNet dataloader')
    parser.add_argument('--base_dir', type=str, default='experiment', help='Base directory for saving models')

    # ---------------------------
    # Training Hyperparameters
    # ---------------------------
    parser.add_argument('--lr', type=float, default=1e-4, help='Learning rate for Autoencoder')
    parser.add_argument('--min_lr', type=float, default=0, help='Minimum learning rate for scheduler')
    parser.add_argument('--epochs', type=int, default=100, help='Number of epochs to train the Autoencoder')
    parser.add_argument('--initial_iters', type=int, default=1000, help='Number of iterations for initial autoencoder fit')
    parser.add_argument('--total_blocks', type=int, default=12, help='Number of transformer blocks to compress')
    parser.add_argument('--eval_interval', type=int, default=200000, help='Number of iterations to evaluate the model')

    # ---------------------------
    # Loss and Regularization
    # ---------------------------
    parser.add_argument('--ce_weight', type=float, default=1.0, help='Weight for CE loss')
    parser.add_argument('--mse_weight', type=float, default=1.0, help='Weight for MSE loss')
    parser.add_argument('--distillation_weight', type=float, default=3e3, help='Weight for distillation loss')
    parser.add_argument('--weight_decay', type=float, default=0.05, help='Weight decay')
    parser.add_argument('--momentum', type=float, default=0.9, help='SGD momentum')
    parser.add_argument('--rank', type=int, default=276, help='Rank for encoded weight matrices')

    # ---------------------------
    # Special Training Modes
    # ---------------------------
    parser.add_argument('--skip_qkv', action='store_true', help='Skip compressing QKV layers')
    parser.add_argument('--mixup', action='store_true', help='Use mixup for training')
    parser.add_argument('--finetune_other_params', action='store_true', help='Finetune other parameters of the model')
    parser.add_argument('--distilled_model', action='store_true', help='Use distilled DeiT for teacher supervision')
    parser.add_argument('--warmup', action='store_true', help='Use warmup scheduler')

    # ---------------------------
    # Pruning Parameters
    # ---------------------------
    parser.add_argument('--prune_threshold', type=float, default=1e-6,
                        help='Small threshold for masking unimportant weights')

    # ---------------------------
    # WandB Parameters
    # ---------------------------
    parser.add_argument('--use_wandb', action='store_true', help='Enable wandb logging')
    parser.add_argument('--wandb_project', type=str, default='DeepCompress-ViT')
    parser.add_argument('--wandb_entity', type=str, default=None)

    args = parser.parse_args()

    # Defaults
    args.finetune_other_params = True
    args.distilled_model = True

    main(args)
