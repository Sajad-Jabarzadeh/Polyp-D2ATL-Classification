from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torchvision.datasets as datasets
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
from tqdm import tqdm

from polyp_d2atl.models import create_model
from polyp_d2atl.utils.metrics import (
    compute_classification_metrics,
    compute_confusion_matrix,
)
from polyp_d2atl.utils.normalization import batchwise_normalize


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate Polyp-D2ATL.")

    parser.add_argument("--data_dir", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)

    parser.add_argument("--split_name", type=str, default="test")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--image_size", type=int, default=224)
    parser.add_argument("--feat_dim", type=int, default=512)
    parser.add_argument("--dropout", type=float, default=0.4)

    return parser.parse_args()


def load_checkpoint(
    model: torch.nn.Module,
    checkpoint_path: str | Path,
    device: torch.device,
) -> None:
    checkpoint_path = Path(checkpoint_path)

    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location=device)

    if isinstance(checkpoint, dict) and "model" in checkpoint:
        state_dict = checkpoint["model"]
    else:
        state_dict = checkpoint

    missing_keys, unexpected_keys = model.load_state_dict(state_dict, strict=False)

    print(f"Loaded checkpoint: {checkpoint_path}")
    print(f"Missing keys: {len(missing_keys)}")
    print(f"Unexpected keys: {len(unexpected_keys)}")


def save_confusion_matrix(
    cm: np.ndarray,
    class_names: list[str],
    output_path: Path,
    title: str,
) -> None:
    plt.figure(figsize=(10, 8))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
    )
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def main() -> None:
    args = parse_args()

    data_dir = Path(args.data_dir)
    checkpoint_path = Path(args.checkpoint)
    output_dir = Path(args.output_dir)

    output_dir.mkdir(parents=True, exist_ok=True)

    if not data_dir.exists():
        raise FileNotFoundError(f"Dataset directory not found: {data_dir}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"

    transform = transforms.Compose(
        [
            transforms.Resize((args.image_size, args.image_size)),
            transforms.ToTensor(),
        ]
    )

    dataset = datasets.ImageFolder(root=str(data_dir), transform=transform)
    num_classes = len(dataset.classes)

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=args.num_workers > 0,
    )

    model = create_model(
        num_classes=num_classes,
        pretrain_path=None,
        feat_dim=args.feat_dim,
        dropout=args.dropout,
    ).to(device)

    load_checkpoint(model, checkpoint_path, device)
    model.eval()

    all_true = []
    all_pred = []
    all_probs = []

    with torch.no_grad():
        for imgs, labels in tqdm(loader, desc=f"Evaluating {args.split_name}"):
            imgs = imgs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            imgs = batchwise_normalize(imgs)

            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                logits = model(imgs)
                probs = torch.softmax(logits, dim=1)
                preds = probs.argmax(dim=1)

            all_true.extend(labels.detach().cpu().numpy().tolist())
            all_pred.extend(preds.detach().cpu().numpy().tolist())
            all_probs.extend(probs.detach().cpu().numpy().tolist())

    metrics = compute_classification_metrics(all_true, all_pred, num_classes)
    cm = compute_confusion_matrix(all_true, all_pred, num_classes)

    print(f"\n=== {args.split_name} Results ===")
    print(f"Accuracy: {metrics['accuracy'] * 100:.2f}%")
    print(f"Macro F1: {metrics['macro_f1']:.4f}")
    print(f"Macro Precision: {metrics['macro_precision']:.4f}")
    print(f"Macro Recall: {metrics['macro_recall']:.4f}")
    print(f"MCC: {metrics['mcc']:.4f}")
    print(f"Specificity: {metrics['specificity']:.4f}")
    print("Confusion Matrix:")
    print(cm)

    cm_path = output_dir / f"{args.split_name}_confusion_matrix.png"
    save_confusion_matrix(
        cm=cm,
        class_names=dataset.classes,
        output_path=cm_path,
        title=f"{args.split_name} Confusion Matrix",
    )

    summary_path = output_dir / f"{args.split_name}_metrics.csv"
    pd.DataFrame(
        [
            {
                "checkpoint": str(checkpoint_path),
                "data_dir": str(data_dir),
                "accuracy_percent": metrics["accuracy"] * 100,
                "macro_f1": metrics["macro_f1"],
                "macro_precision": metrics["macro_precision"],
                "macro_recall": metrics["macro_recall"],
                "mcc": metrics["mcc"],
                "specificity": metrics["specificity"],
                "num_samples": len(dataset),
                "classes": "|".join(dataset.classes),
            }
        ]
    ).to_csv(summary_path, index=False)

    predictions_path = output_dir / f"{args.split_name}_predictions.csv"
    predictions_df = pd.DataFrame(
        {
            "path": [path for path, _ in dataset.samples],
            "y_true": [label for _, label in dataset.samples],
            "y_pred": all_pred,
        }
    )

    probs_array = np.array(all_probs)

    for class_index, class_name in enumerate(dataset.classes):
        predictions_df[f"prob_{class_name}"] = probs_array[:, class_index]

    predictions_df.to_csv(predictions_path, index=False)

    print(f"Saved confusion matrix to: {cm_path}")
    print(f"Saved metrics to: {summary_path}")
    print(f"Saved predictions to: {predictions_path}")


if __name__ == "__main__":
    main()