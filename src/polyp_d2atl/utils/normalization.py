from __future__ import annotations

import torch


def batchwise_normalize(imgs: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    mean = imgs.mean(dim=(0, 2, 3), keepdim=True)
    std = imgs.std(dim=(0, 2, 3), keepdim=True, unbiased=False)
    return (imgs - mean) / (std + eps)