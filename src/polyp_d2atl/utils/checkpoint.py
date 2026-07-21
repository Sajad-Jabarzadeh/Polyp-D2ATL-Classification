from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import torch


def extract_epoch_from_name(path: str | Path) -> int | None:
    match = re.search(r"epoch_(\d+)", Path(path).name)
    return int(match.group(1)) if match else None


def find_latest_checkpoint(output_dir: str | Path) -> Path | None:
    output_dir = Path(output_dir)

    checkpoints = []
    for path in output_dir.glob("checkpoint_epoch_*.pth"):
        epoch = extract_epoch_from_name(path)
        if epoch is not None:
            checkpoints.append((path, epoch))

    if not checkpoints:
        return None

    checkpoints.sort(key=lambda item: item[1])
    return checkpoints[-1][0]


def load_checkpoint_state(
    checkpoint_path: str | Path,
    device: torch.device,
) -> dict[str, Any]:
    checkpoint_path = Path(checkpoint_path)

    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location=device)

    if not isinstance(checkpoint, dict):
        return {"model": checkpoint}

    return checkpoint


def save_full_checkpoint(
    path: str | Path,
    epoch: int,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    scaler: torch.amp.GradScaler | None,
    best_val_acc: float,
    best_val_f1: float,
    reached_threshold: bool,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    torch.save(
        {
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict() if scaler is not None else None,
            "best_val_acc": best_val_acc,
            "best_val_f1": best_val_f1,
            "reached_threshold": reached_threshold,
        },
        path,
    )