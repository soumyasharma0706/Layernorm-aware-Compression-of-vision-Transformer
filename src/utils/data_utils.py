import os, time, random, json
import torch
import numpy as np
from torch.utils.data import DataLoader
from torch.utils.data import Dataset
from torchvision import datasets, transforms
from tqdm import tqdm
from timm.data import create_transform


def build_train_transforms():
    transform = create_transform(
            input_size=224,
            is_training=True,
            color_jitter=0.4,
            auto_augment='rand-m9-mstd0.5-inc1',
            interpolation='bicubic',
            re_prob=0.25,
            re_mode='pixel',
            re_count=1,
        )
    return transform


def get_dataloaders_imagenet(BATCH_SIZE = 128):
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]

    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean, std)
    ])
    train_transform = build_train_transforms()
    # print(train_transform) 
    
    test_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean, std)
    ])  # here is actually the validation dataset

    # Allow overriding the ImageNet root via environment variable. Default to this path.
    imagenet_root = os.environ.get('IMAGENET_ROOT', '/storage/krish/mproject/imagenet_new')

    st = time.time()
    # If user has already prepared train/val folders and a wnid mapping, prefer ImageFolder
    train_folder = os.path.join(imagenet_root, 'train')
    val_folder = os.path.join(imagenet_root, 'val')
    wnid_map_path = os.path.join(imagenet_root, 'wnid_to_idx.json')

    if os.path.exists(wnid_map_path) and os.path.exists(train_folder) and os.path.exists(val_folder):
        # Use ImageFolder silently (no torchvision devkit requirement)
        train_data = datasets.ImageFolder(root=train_folder, transform=train_transform)
        test_data = datasets.ImageFolder(root=val_folder, transform=test_transform)

        # Remap ImageFolder targets to canonical ImageNet indices using wnid_to_idx.json
        try:
            with open(wnid_map_path, 'r') as f:
                wnid_to_idx = json.load(f)

            def remap_dataset(ds):
                new_samples = []
                for path, _ in ds.samples:
                    wnid = os.path.basename(os.path.dirname(path))
                    if wnid not in wnid_to_idx:
                        raise KeyError(f"WNID {wnid} not found in {wnid_map_path}")
                    new_samples.append((path, int(wnid_to_idx[wnid])))
                ds.samples = new_samples
                ds.targets = [s[1] for s in new_samples]

            remap_dataset(train_data)
            remap_dataset(test_data)
            print('Using ImageFolder with wnid_to_idx.json (no devkit needed)')
        except Exception as ex:
            print('Failed to remap ImageFolder labels using wnid_to_idx.json:', ex)
            print('Proceeding without remapping; labels may not match pretrained model ordering.')
    else:
        # Try the torchvision ImageNet dataset (requires devkit in imagenet_root)
        try:
            train_data = datasets.ImageNet(root=imagenet_root, split='train', transform=train_transform)
            test_data = datasets.ImageNet(root=imagenet_root, split='val', transform=test_transform)
            print('ImageNet devkit found; using torchvision.datasets.ImageNet')
            print('time:', time.time()-st)
        except RuntimeError as e:
            # Fallback to ImageFolder layout: imagenet_root/train and imagenet_root/val
            print(f"torchvision.datasets.ImageNet failed: {e}\nFalling back to ImageFolder. Ensure folders at {imagenet_root}/train and {imagenet_root}/val")
            train_folder = os.path.join(imagenet_root, 'train')
            val_folder = os.path.join(imagenet_root, 'val')
            train_data = datasets.ImageFolder(root=train_folder, transform=train_transform)
            test_data = datasets.ImageFolder(root=val_folder, transform=test_transform)

            # If wnid_to_idx.json exists (created by prepare script), remap ImageFolder targets to canonical ImageNet indices
            if os.path.exists(wnid_map_path):
                try:
                    with open(wnid_map_path, 'r') as f:
                        wnid_to_idx = json.load(f)

                    def remap_dataset(ds):
                        new_samples = []
                        for path, _ in ds.samples:
                            wnid = os.path.basename(os.path.dirname(path))
                            if wnid not in wnid_to_idx:
                                raise KeyError(f"WNID {wnid} not found in {wnid_map_path}")
                            new_samples.append((path, int(wnid_to_idx[wnid])))
                        ds.samples = new_samples
                        ds.targets = [s[1] for s in new_samples]

                    remap_dataset(train_data)
                    remap_dataset(test_data)
                    print('Remapped ImageFolder labels using wnid_to_idx.json')
                except Exception as ex:
                    print('Failed to remap ImageFolder labels using wnid_to_idx.json:', ex)
                    print('Proceeding without remapping; labels may not match pretrained model ordering.')
        
    train_loader = torch.utils.data.DataLoader(
                    train_data,
                    batch_size=BATCH_SIZE,
                    shuffle=True,
                    num_workers=4,
                    pin_memory=True)
    
    test_loader = torch.utils.data.DataLoader(test_data,
                                              batch_size=BATCH_SIZE,
                                              shuffle=False,
                                              num_workers=4,
                                              pin_memory=True)
    return train_loader, test_loader


def get_dataloaders_cifar10(BATCH_SIZE = 128):
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]

    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean, std)
    ])
    # train_transform = build_train_transforms()
    print(train_transform)
    
    test_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean, std)
    ])  # here is actually the validation dataset

    st = time.time()
    train_data = datasets.CIFAR10(root='/data/cifar10_data', train=True, transform=train_transform, download=True)
    print('time:', time.time()-st)
    test_data = datasets.CIFAR10(root='/data/cifar10_data', train=False, transform=test_transform)
        
    train_loader = torch.utils.data.DataLoader(
                    train_data,
                    batch_size=BATCH_SIZE,
                    shuffle=True,
                    num_workers=4,
                    pin_memory=True)
    
    test_loader = torch.utils.data.DataLoader(test_data,
                                              batch_size=BATCH_SIZE,
                                              shuffle=False,
                                              num_workers=4,
                                              pin_memory=True)
    return train_loader, test_loader