# Layernorm aware compression of vision transformer 
Code for DeepCompress-ViT for compressing it more without having any more change in accuracy.
 
## Requirements
- Python 3.8.19  
- PyTorch 2.3.1
- torchvision 0.18.1
- timm 1.0.7

Install dependencies:
```bash
pip install -r requirements.txt
```

## Table of Contents
1. [Training](#1-training)
2. [Download Pre-trained Weights](#2-download-pre-trained-weights)
3. [Inference](#3-inference)
4. [Post-Training Quantization (PTQ) with Knowledge Distillation](#4-post-training-quantization-ptq-with-knowledge-distillation)
5. [Pruning Encoded Weights with Knowledge Distillation](#5-pruning-encoded-weights-with-knowledge-distillation)
6. [Optional CIFAR-10 Evaluation](#6-optional-cifar-10-evaluation)

---

## 1. Training
```bash
# Train a compressed DeiT-Small backbone (rank 277)
python main.py \
  --model_name deit_small_patch16_224 \
  --batch_size 256 \
  --epochs 275 \
  --eval_interval 20000 \
  --mixed_precision \
  --device cuda:0 \
  --base_dir small_rank_277 \
  --distillation_weight 3000 \
  --initial_iters 1000 \
  --finetune_other_params \
  --rank 277 \
  --distilled_model

# Train a compressed DeiT-Base backbone (rank 502)
python main.py \
  --model_name deit_base_patch16_224 \
  --batch_size 256 \
  --epochs 275 \
  --eval_interval 20000 \
  --mixed_precision \
  --device cuda:0 \
  --base_dir base_rank_502 \
  --distillation_weight 3000 \
  --initial_iters 1000 \
  --finetune_other_params \
  --rank 502 \
  --distilled_model
```

---

## 2. Download Pre-trained Weights
Download our compressed checkpoints from Google Drive:
- [DeiT-Small (rank 277)](https://drive.google.com/file/d/1-aj_Jnam_fJboS957wdvxEMylIo-Oip8/view?usp=drive_link)
- [DeiT-Base (rank 502)](https://drive.google.com/file/d/1zh3Q4aTB_sVMros2ilZd02kEq8RboNCh/view?usp=drive_link)

The files should be placed in the following directory structure:
```
saved_models/
├── small_rank_277/
│   └── deit_small_patch16_224.pth
└── base_rank_502/
    └── deit_base_patch16_224.pth
```

---

## 3. Inference
```bash
# Inference with small model
python inference.py \
  --model_name deit_small_patch16_224 \
  --batch_size 256 \
  --device cuda:0 \
  --rank 277 \
  --mixed_precision \
  --state_path saved_models/small_rank_277/deit_small_patch16_224.pth

# Inference with base model
python inference.py \
  --model_name deit_base_patch16_224 \
  --batch_size 256 \
  --device cuda:0 \
  --rank 502 \
  --mixed_precision \
  --state_path saved_models/base_rank_502/deit_base_patch16_224.pth
```

---

## 4. Post-Training Quantization (PTQ) with Knowledge Distillation

Apply channel-wise quantization to LayerNorm parameters and recover accuracy using knowledge distillation from the teacher model.

### Features
- **Channel-wise min-max quantization** of LayerNorm weights and biases
- **Knowledge distillation** to recover accuracy after quantization
- Fine-tuning only LayerNorm parameters (frozen compressed weights)
- Support for 8-bit, 4-bit, or custom bit-width quantization

### Usage

```bash
# PTQ with 8-bit quantization and 5 epochs of KD fine-tuning
python layernorm_ptq_with_kd.py \
    --model_name deit_small_patch16_224 \
    --batch_size 128 \
    --device cuda:0 \
    --state_path saved_models/small_rank_277/deit_small_patch16_224.pth \
    --dataset imagenet \
    --nbits 8 \
    --rank 277 \
    --total_blocks 12 \
    --kd_epochs 5 \
    --kd_lr 1e-5 \
    --temperature 4.0 \
    --ce_weight 1.0 \
    --kd_weight 0.5 \
    --max_batches_per_epoch 100

# PTQ with 4-bit quantization (more aggressive)
python layernorm_ptq_with_kd.py \
    --model_name deit_small_patch16_224 \
    --batch_size 128 \
    --device cuda:0 \
    --state_path saved_models/small_rank_277/deit_small_patch16_224.pth \
    --dataset imagenet \
    --nbits 4 \
    --rank 277 \
    --total_blocks 12 \
    --kd_epochs 10 \
    --kd_lr 1e-5 \
    --temperature 4.0 \
    --ce_weight 1.0 \
    --kd_weight 0.5
```

### Key Arguments
- `--nbits`: Quantization bit-width (default: 8)
- `--kd_epochs`: Number of knowledge distillation epochs (0 = no fine-tuning)
- `--kd_lr`: Learning rate for KD fine-tuning
- `--temperature`: Temperature for knowledge distillation softmax
- `--ce_weight`: Weight for cross-entropy loss with ground truth
- `--kd_weight`: Weight for KD loss with teacher outputs
- `--max_batches_per_epoch`: Limit batches per epoch for faster iteration
- `--requantize_every_epoch`: Re-apply quantization at the start of each epoch (QAT-style)

### Output
The script saves the quantized model with suffix `_ln_ptq_{nbits}bit_kd{epochs}e_T{temperature}.pth`:
```
saved_models/small_rank_277/deit_small_patch16_224_ln_ptq_8bit_kd5e_T4.0.pth
```

---

## 5. Pruning Encoded Weights with Knowledge Distillation

Prune the encoded weights (encoder outputs), decoder weights, and first/last layers with iterative fine-tuning using knowledge distillation.

### Features
- **Iterative pruning and fine-tuning** for gradual accuracy recovery
- **Separate sparsity levels** for encoded weights, patch embedding, and classifier head
- **Knowledge distillation** from the original uncompressed model
- **Training visualization** with accuracy and loss plots

### Usage

```bash
# Prune encoded weights with KD
python scripts/prune_encoded_weights.py \
    --state_path saved_models/small_rank_277/deit_small_patch16_224.pth \
    --model_name deit_small_patch16_224 \
    --dataset imagenet \
    --batch_size 256 \
    --device cuda:0 \
    --rank 277 \
    --total_blocks 12 \
    --encoded_sparsity 0.01 \
    --patch_embed_sparsity 0.02 \
    --head_sparsity 0.02 \
    --steps 2 \
    --finetune_epochs 3 \
    --lr 1e-4 \
    --ce_weight 1.0 \
    --kd_weight 0.5 \
    --temperature 4.0 \
    --use_teacher \
    --mixed_precision
```

### Key Arguments
- `--encoded_sparsity`: Sparsity level for encoded weights (0.01 = 1%)
- `--patch_embed_sparsity`: Sparsity level for patch embedding layer (0.02 = 2%)
- `--head_sparsity`: Sparsity level for classifier head (0.02 = 2%)
- `--steps`: Number of pruning iterations
- `--finetune_epochs`: Epochs of fine-tuning per pruning step
- `--ce_weight`: Weight for cross-entropy loss
- `--kd_weight`: Weight for knowledge distillation loss
- `--temperature`: Temperature for KD softmax
- `--use_teacher`: Enable teacher model for KD (recommended)
- `--output_dir`: Directory to save training plots (default: same as state_path)

### Output
The script saves:
1. Pruned model: `deit_small_patch16_224_encoded_pruned.pth`
2. Training visualization plots:
   - `training_metrics.png`: Accuracy and loss curves across all steps
   - `step_comparison.png`: Final metrics comparison per pruning step

---

## 6. Optional CIFAR-10 Evaluation

Evaluate our models on the CIFAR-10 dataset (resized to 224x224) using our pre-trained checkpoints.

### Download Pre-trained Models
- [DeiT-Small (uncompressed, 97.29% Top-1 Acc)](https://drive.google.com/file/d/1xuKle-QN-AUhK4oeRrobFNL0OElQhL9j/view?usp=sharing)
- [DeepCompress-ViT-DeiT-S (compressed rank 277, 96.73% Top-1 Acc)](https://drive.google.com/file/d/1c9q6AH3Nr90ALtQOq9Lt8u1Rv8Zld2r1/view?usp=sharing)

### Directory Structure
```
saved_models/
├── small_rank_277_cifar10/
│   └── deit_small_patch16_224.pth
└── deit_small_cifar10_best.pth
```

### Run Evaluation
```bash
# Evaluate compressed DeiT-Small on CIFAR-10
python inference.py \
  --model_name deit_small_patch16_224 \
  --batch_size 256 \
  --device cuda:0 \
  --rank 277 \
  --mixed_precision \
  --state_path saved_models/small_rank_277_cifar10/deit_small_patch16_224.pth \
  --dataset cifar10
```
