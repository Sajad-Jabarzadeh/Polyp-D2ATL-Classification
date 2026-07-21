from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torchvision.datasets as datasets
import torchvision.transforms as transforms
from torch.utils.data import DataLoader


def build_transforms(
    train: bool,
    image_size: int = 224,
) -> transforms.Compose:
    if train:
        return transforms.Compose(
            [
                transforms.Resize((image_size, image_size)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomVerticalFlip(p=0.5),
                transforms.ColorJitter(brightness=0.2, contrast=0.2),
                transforms.RandomRotation(10),
                transforms.ToTensor(),
            ]
        )

    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
        ]
    )


def build_imagefolder_dataset(
    data_dir: str | Path,
    train: bool,
    image_size: int = 224,
) -> datasets.ImageFolder:
    data_dir = Path(data_dir)

    if not data_dir.exists():
        raise FileNotFoundError(f"Dataset directory not found: {data_dir}")

    return datasets.ImageFolder(
        root=str(data_dir),
        transform=build_transforms(train=train, image_size=image_size),
    )


def build_loader(
    dataset: datasets.ImageFolder,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    device: torch.device,
) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=num_workers > 0,
    )


def compute_class_weights(
    targets: list[int],
    num_classes: int,
    device: torch.device,
) -> torch.Tensor:
    class_counts = np.bincount(targets, minlength=num_classes)
    class_weights = 1.0 / (class_counts + 1e-6)
    class_weights = class_weights / class_weights.sum() * num_classes

    return torch.tensor(class_weights, dtype=torch.float32, device=device)


def build_dataloaders(
    train_dir: str | Path,
    valid_dir: str | Path,
    batch_size: int,
    num_workers: int,
    image_size: int,
    device: torch.device,
) -> tuple[datasets.ImageFolder, datasets.ImageFolder, DataLoader, DataLoader]:
    train_dataset = build_imagefolder_dataset(
        train_dir,
        train=True,
        image_size=image_size,
    )

    valid_dataset = build_imagefolder_dataset(
        valid_dir,
        train=False,
        image_size=image_size,
    )

    train_loader = build_loader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        device=device,
    )

    valid_loader = build_loader(
        valid_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        device=device,
    )

    return train_dataset, valid_dataset, train_loader, valid_loader