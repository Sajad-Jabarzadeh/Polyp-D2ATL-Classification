from __future__ import annotations

import argparse
import csv
import random
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
import torch.optim as optim
from sklearn.metrics import confusion_matrix, f1_score
from tqdm import tqdm

from polyp_d2atl.data import build_dataloaders, compute_class_weights
from polyp_d2atl.losses import FocalLoss
from polyp_d2atl.models import create_model
from polyp_d2atl.utils.checkpoint import (
    find_latest_checkpoint,
    load_checkpoint_state,
    save_full_checkpoint,
)
from polyp_d2atl.utils.metrics import compute_classification_metrics
from polyp_d2atl.utils.normalization import batchwise_normalize


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Polyp-D2ATL.")

    parser.add_argument("--train_dir", type=str, required=True)
    parser.add_argument("--valid_dir", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)

    parser.add_argument("--pretrain_path", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=400)
    parser.add_argument("--warmup_epochs", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--image_size", type=int, default=224)

    parser.add_argument("--feat_dim", type=int, default=512)
    parser.add_argument("--dropout", type=float, default=0.4)

    parser.add_argument("--warmup_lr", type=float, default=2e-4)
    parser.add_argument("--backbone_lr", type=float, default=1e-5)
    parser.add_argument("--head_lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)

    parser.add_argument("--mixup_prob", type=float, default=0.6)
    parser.add_argument("--mixup_alpha", type=float, default=0.4)

    parser.add_argument("--focal_gamma", type=float, default=2.0)
    parser.add_argument("--label_smoothing", type=float, default=0.05)

    parser.add_argument("--save_threshold", type=float, default=70.0)
    parser.add_argument("--min_delta", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--resume", action="store_true")

    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def set_backbone_trainable(model: torch.nn.Module, trainable: bool) -> None:
    for parameter in model.backbone.parameters():
        parameter.requires_grad = trainable


def build_warmup_optimizer(
    model: torch.nn.Module,
    lr: float,
    weight_decay: float,
) -> tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.LRScheduler]:
    parameters = (
        list(model.cbam_l4.parameters())
        + list(model.proj_l3.parameters())
        + list(model.fuse.parameters())
        + list(model.gem.parameters())
        + list(model.feature_head.parameters())
        + list(model.classifier.parameters())
    )

    optimizer = optim.AdamW(parameters, lr=lr, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=200)

    return optimizer, scheduler


def build_unfrozen_optimizer(
    model: torch.nn.Module,
    backbone_lr: float,
    head_lr: float,
    weight_decay: float,
) -> tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.LRScheduler]:
    optimizer = optim.AdamW(
        [
            {"params": model.backbone.parameters(), "lr": backbone_lr},
            {"params": model.cbam_l4.parameters(), "lr": head_lr},
            {"params": model.proj_l3.parameters(), "lr": head_lr},
            {"params": model.fuse.parameters(), "lr": head_lr},
            {"params": model.gem.parameters(), "lr": head_lr},
            {"params": model.feature_head.parameters(), "lr": head_lr},
            {"params": model.classifier.parameters(), "lr": head_lr},
        ],
        weight_decay=weight_decay,
    )

    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=200)

    return optimizer, scheduler


def mixup_data(
    x: torch.Tensor,
    y: torch.Tensor,
    alpha: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    lam = np.random.beta(alpha, alpha) if alpha > 0 else 1.0
    batch_size = x.size(0)
    index = torch.randperm(batch_size, device=x.device)

    mixed_x = lam * x + (1.0 - lam) * x[index]
    y_a = y
    y_b = y[index]

    return mixed_x, y_a, y_b, float(lam)


def mixup_criterion(
    criterion: torch.nn.Module,
    pred: torch.Tensor,
    y_a: torch.Tensor,
    y_b: torch.Tensor,
    lam: float,
) -> torch.Tensor:
    return lam * criterion(pred, y_a) + (1.0 - lam) * criterion(pred, y_b)


def save_confusion_matrix(
    y_true: list[int],
    y_pred: list[int],
    class_names: list[str],
    output_path: Path,
    title: str,
) -> None:
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))

    plt.figure(figsize=(10, 8))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
    )
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def append_log_row(log_path: Path, row: dict) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)

    write_header = not log_path.exists()

    with log_path.open("a", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(row.keys()))

        if write_header:
            writer.writeheader()

        writer.writerow(row)


def train_one_epoch(
    model: torch.nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    use_amp: bool,
    mixup_prob: float,
    mixup_alpha: float,
) -> tuple[float, float, float, list[int], list[int]]:
    model.train()

    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    all_labels = []
    all_preds = []

    for imgs, labels in tqdm(loader, desc="Training"):
        imgs = imgs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        imgs = batchwise_normalize(imgs)

        optimizer.zero_grad(set_to_none=True)

        use_mixup = np.random.rand() < mixup_prob

        if use_mixup:
            imgs_input, y_a, y_b, lam = mixup_data(imgs, labels, alpha=mixup_alpha)
        else:
            imgs_input, y_a, y_b, lam = imgs, labels, labels, 1.0

        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            logits = model(imgs_input)

            if use_mixup:
                loss = mixup_criterion(criterion, logits, y_a, y_b, lam)
            else:
                loss = criterion(logits, labels)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        preds = logits.argmax(dim=1)

        total_loss += loss.item() * imgs.size(0)
        total_correct += preds.eq(labels).sum().item()
        total_samples += labels.size(0)

        all_labels.extend(labels.detach().cpu().numpy().tolist())
        all_preds.extend(preds.detach().cpu().numpy().tolist())

    avg_loss = total_loss / max(total_samples, 1)
    accuracy = 100.0 * total_correct / max(total_samples, 1)
    macro_f1 = f1_score(all_labels, all_preds, average="macro", zero_division=0)

    return avg_loss, accuracy, macro_f1, all_labels, all_preds


def validate_one_epoch(
    model: torch.nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: torch.nn.Module,
    device: torch.device,
    use_amp: bool,
) -> tuple[float, float, float, list[int], list[int]]:
    model.eval()

    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    all_labels = []
    all_preds = []

    with torch.no_grad():
        for imgs, labels in tqdm(loader, desc="Validating"):
            imgs = imgs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            imgs = batchwise_normalize(imgs)

            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                logits = model(imgs)
                loss = criterion(logits, labels)

            preds = logits.argmax(dim=1)

            total_loss += loss.item() * imgs.size(0)
            total_correct += preds.eq(labels).sum().item()
            total_samples += labels.size(0)

            all_labels.extend(labels.detach().cpu().numpy().tolist())
            all_preds.extend(preds.detach().cpu().numpy().tolist())

    avg_loss = total_loss / max(total_samples, 1)
    accuracy = 100.0 * total_correct / max(total_samples, 1)
    macro_f1 = f1_score(all_labels, all_preds, average="macro", zero_division=0)

    return avg_loss, accuracy, macro_f1, all_labels, all_preds


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"

    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    train_dataset, valid_dataset, train_loader, valid_loader = build_dataloaders(
        train_dir=args.train_dir,
        valid_dir=args.valid_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        image_size=args.image_size,
        device=device,
    )

    num_classes = len(train_dataset.classes)
    class_weights = compute_class_weights(
        targets=train_dataset.targets,
        num_classes=num_classes,
        device=device,
    )

    model = create_model(
        num_classes=num_classes,
        pretrain_path=args.pretrain_path,
        feat_dim=args.feat_dim,
        dropout=args.dropout,
    ).to(device)

    criterion = FocalLoss(
        alpha=class_weights,
        gamma=args.focal_gamma,
        reduction="mean",
        label_smoothing=args.label_smoothing,
    )

    best_val_acc = 0.0
    best_val_f1 = 0.0
    reached_threshold = False
    start_epoch = 1

    set_backbone_trainable(model, False)

    optimizer, scheduler = build_warmup_optimizer(
        model=model,
        lr=args.warmup_lr,
        weight_decay=args.weight_decay,
    )

    if args.resume:
        latest_checkpoint = find_latest_checkpoint(output_dir)

        if latest_checkpoint is not None:
            checkpoint = load_checkpoint_state(latest_checkpoint, device)
            checkpoint_epoch = int(checkpoint.get("epoch", 0))

            if checkpoint_epoch >= args.warmup_epochs:
                set_backbone_trainable(model, True)
                optimizer, scheduler = build_unfrozen_optimizer(
                    model=model,
                    backbone_lr=args.backbone_lr,
                    head_lr=args.head_lr,
                    weight_decay=args.weight_decay,
                )

            model.load_state_dict(checkpoint["model"])
            optimizer.load_state_dict(checkpoint["optimizer"])
            scheduler.load_state_dict(checkpoint["scheduler"])

            if use_amp and checkpoint.get("scaler") is not None:
                scaler.load_state_dict(checkpoint["scaler"])

            start_epoch = checkpoint_epoch + 1
            best_val_acc = float(checkpoint.get("best_val_acc", 0.0))
            best_val_f1 = float(checkpoint.get("best_val_f1", 0.0))
            reached_threshold = bool(checkpoint.get("reached_threshold", False))

            print(f"Resumed from: {latest_checkpoint}")

    log_path = output_dir / "training_log.csv"

    print(f"Device: {device}")
    print(f"Train samples: {len(train_dataset)}")
    print(f"Valid samples: {len(valid_dataset)}")
    print(f"Classes: {train_dataset.classes}")
    print(f"Starting epoch: {start_epoch}")

    for epoch in range(start_epoch, args.epochs + 1):
        print(f"\nEpoch {epoch}/{args.epochs}")

        if epoch == args.warmup_epochs + 1:
            set_backbone_trainable(model, True)
            optimizer, scheduler = build_unfrozen_optimizer(
                model=model,
                backbone_lr=args.backbone_lr,
                head_lr=args.head_lr,
                weight_decay=args.weight_decay,
            )
            print("Backbone unfrozen.")

        train_loss, train_acc, train_f1, train_labels, train_preds = train_one_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            scaler=scaler,
            device=device,
            use_amp=use_amp,
            mixup_prob=args.mixup_prob,
            mixup_alpha=args.mixup_alpha,
        )

        val_loss, val_acc, val_f1, val_labels, val_preds = validate_one_epoch(
            model=model,
            loader=valid_loader,
            criterion=criterion,
            device=device,
            use_amp=use_amp,
        )

        train_metrics = compute_classification_metrics(
            train_labels,
            train_preds,
            num_classes,
        )

        val_metrics = compute_classification_metrics(
            val_labels,
            val_preds,
            num_classes,
        )

        print(f"Train Loss: {train_loss:.4f} | Acc: {train_acc:.2f}% | F1: {train_f1:.4f}")
        print(f"Val   Loss: {val_loss:.4f} | Acc: {val_acc:.2f}% | F1: {val_f1:.4f}")

        if val_acc >= args.save_threshold:
            reached_threshold = True

        save_by_acc = reached_threshold and (val_acc > best_val_acc + args.min_delta)
        save_by_f1 = reached_threshold and (val_f1 > best_val_f1 + args.min_delta)

        if save_by_acc or save_by_f1:
            if save_by_acc:
                best_val_acc = val_acc

            if save_by_f1:
                best_val_f1 = val_f1

            best_model_path = output_dir / f"best_model_epoch_{epoch}_acc_{val_acc:.2f}_f1_{val_f1 * 100:.2f}.pth"
            torch.save(model.state_dict(), best_model_path)

            checkpoint_path = output_dir / f"checkpoint_epoch_{epoch}.pth"
            save_full_checkpoint(
                path=checkpoint_path,
                epoch=epoch,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                scaler=scaler if use_amp else None,
                best_val_acc=best_val_acc,
                best_val_f1=best_val_f1,
                reached_threshold=reached_threshold,
            )

            cm_path = output_dir / f"validation_confusion_matrix_epoch_{epoch}.png"
            save_confusion_matrix(
                y_true=val_labels,
                y_pred=val_preds,
                class_names=valid_dataset.classes,
                output_path=cm_path,
                title=f"Validation Confusion Matrix - Epoch {epoch}",
            )

            print(f"Saved best model: {best_model_path}")
            print(f"Saved checkpoint: {checkpoint_path}")
            print(f"Saved confusion matrix: {cm_path}")

        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_acc_percent": train_acc,
            "train_macro_f1": train_f1,
            "train_precision": train_metrics["macro_precision"],
            "train_recall": train_metrics["macro_recall"],
            "train_mcc": train_metrics["mcc"],
            "train_specificity": train_metrics["specificity"],
            "val_loss": val_loss,
            "val_acc_percent": val_acc,
            "val_macro_f1": val_f1,
            "val_precision": val_metrics["macro_precision"],
            "val_recall": val_metrics["macro_recall"],
            "val_mcc": val_metrics["mcc"],
            "val_specificity": val_metrics["specificity"],
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }

        append_log_row(log_path, row)
        scheduler.step()

    print(f"Training log saved to: {log_path}")
    print(f"Outputs saved in: {output_dir}")


if __name__ == "__main__":
    main()