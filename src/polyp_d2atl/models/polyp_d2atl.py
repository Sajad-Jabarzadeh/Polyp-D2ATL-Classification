from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .res2net import res2net50_v1b_26w_4s


class GeM(nn.Module):
    def __init__(
        self,
        p: float = 3.0,
        eps: float = 1e-6,
        learn_p: bool = True,
    ) -> None:
        super().__init__()

        self.eps = eps

        if learn_p:
            self.p = nn.Parameter(torch.ones(1) * p)
        else:
            self.register_buffer("p", torch.tensor([p], dtype=torch.float))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        p = torch.clamp(self.p, min=1.0, max=10.0)
        x = x.clamp(min=self.eps).pow(p)
        x = torch.mean(x, dim=(-1, -2), keepdim=False)
        x = x.pow(1.0 / p)
        return x


class ChannelAttention(nn.Module):
    def __init__(self, channels: int, reduction: int = 16) -> None:
        super().__init__()

        hidden = max(channels // reduction, 4)

        self.mlp = nn.Sequential(
            nn.Linear(channels, hidden, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, channels, bias=False),
        )

        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, channels, _, _ = x.shape

        avg = torch.mean(x, dim=(2, 3), keepdim=False)
        max_values = torch.amax(x, dim=(2, 3), keepdim=False)

        attention = self.mlp(avg) + self.mlp(max_values)
        attention = self.sigmoid(attention).view(batch_size, channels, 1, 1)

        return x * attention


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size: int = 7) -> None:
        super().__init__()

        padding = kernel_size // 2

        self.conv = nn.Conv2d(
            2,
            1,
            kernel_size=kernel_size,
            padding=padding,
            bias=False,
        )

        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg = torch.mean(x, dim=1, keepdim=True)
        max_values = torch.amax(x, dim=1, keepdim=True)

        attention = torch.cat([avg, max_values], dim=1)
        attention = self.sigmoid(self.conv(attention))

        return x * attention


class CBAM(nn.Module):
    def __init__(
        self,
        channels: int,
        reduction: int = 16,
        spatial_kernel: int = 7,
    ) -> None:
        super().__init__()

        self.channel_attention = ChannelAttention(channels, reduction=reduction)
        self.spatial_attention = SpatialAttention(kernel_size=spatial_kernel)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.channel_attention(x)
        x = self.spatial_attention(x)
        return x


class PolypD2ATL(nn.Module):
    def __init__(
        self,
        backbone: nn.Module,
        num_classes: int,
        feat_dim: int = 512,
        dropout: float = 0.4,
        l3_channels: int = 1024,
        l4_channels: int = 2048,
        cbam_reduction: int = 16,
    ) -> None:
        super().__init__()

        self.backbone = backbone

        self.cbam_l4 = CBAM(
            l4_channels,
            reduction=cbam_reduction,
            spatial_kernel=7,
        )

        self.proj_l3 = nn.Sequential(
            nn.Conv2d(l3_channels, l4_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(l4_channels),
            nn.ReLU(inplace=True),
        )

        self.fuse = nn.Sequential(
            nn.Conv2d(l4_channels * 2, l4_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(l4_channels),
            nn.ReLU(inplace=True),
        )

        self.gem = GeM(p=3.0, eps=1e-6, learn_p=True)

        self.feature_head = nn.Sequential(
            nn.Linear(l4_channels, feat_dim),
            nn.BatchNorm1d(feat_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
        )

        self.classifier = nn.Linear(feat_dim, num_classes)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        f3, f4 = self.backbone.forward_features(x)

        f4_attention = self.cbam_l4(f4)
        f3_projected = self.proj_l3(f3)

        if f3_projected.shape[-2:] != f4_attention.shape[-2:]:
            f3_projected = F.interpolate(
                f3_projected,
                size=f4_attention.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )

        fused = torch.cat([f4_attention, f3_projected], dim=1)
        fused = self.fuse(fused)

        return fused

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feature_map = self.forward_features(x)
        pooled = self.gem(feature_map)
        embedding = self.feature_head(pooled)
        logits = self.classifier(embedding)
        return logits


def clean_state_dict_keys(state_dict: dict[str, Any]) -> dict[str, Any]:
    cleaned = {}

    for key, value in state_dict.items():
        new_key = key

        if new_key.startswith("module."):
            new_key = new_key[len("module.") :]

        if new_key.startswith("resnet."):
            new_key = new_key.replace("resnet.", "", 1)

        cleaned[new_key] = value

    return cleaned


def extract_state_dict(checkpoint: Any) -> dict[str, torch.Tensor]:
    if not isinstance(checkpoint, dict):
        raise ValueError("Unsupported checkpoint format.")

    if "state_dict" in checkpoint and isinstance(checkpoint["state_dict"], dict):
        return checkpoint["state_dict"]

    if "model" in checkpoint and isinstance(checkpoint["model"], dict):
        return checkpoint["model"]

    return checkpoint


def load_domain_pretrained_backbone(
    backbone: nn.Module,
    checkpoint_path: str | Path,
) -> dict[str, Any]:
    checkpoint_path = Path(checkpoint_path)

    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Pretrained checkpoint not found: {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    state_dict = extract_state_dict(checkpoint)
    state_dict = clean_state_dict_keys(state_dict)
    state_dict = {k: v for k, v in state_dict.items() if not k.startswith("fc.")}

    model_state = backbone.state_dict()

    matched = {
        key: value
        for key, value in state_dict.items()
        if key in model_state and model_state[key].shape == value.shape
    }

    load_result = backbone.load_state_dict(matched, strict=False)

    total_params = sum(t.numel() for t in model_state.values())
    loaded_params = sum(v.numel() for v in matched.values())

    return {
        "checkpoint_path": str(checkpoint_path),
        "checkpoint_keys": len(state_dict),
        "matched_keys": len(matched),
        "loaded_params": loaded_params,
        "total_params": total_params,
        "loaded_percent": 100.0 * loaded_params / max(total_params, 1),
        "missing_keys": load_result.missing_keys,
        "unexpected_keys": load_result.unexpected_keys,
    }


def create_model(
    num_classes: int,
    pretrain_path: str | Path | None = None,
    feat_dim: int = 512,
    dropout: float = 0.4,
) -> PolypD2ATL:
    backbone = res2net50_v1b_26w_4s(pretrained=False)

    if pretrain_path is not None:
        load_domain_pretrained_backbone(backbone, pretrain_path)

    model = PolypD2ATL(
        backbone=backbone,
        num_classes=num_classes,
        feat_dim=feat_dim,
        dropout=dropout,
        l3_channels=1024,
        l4_channels=2048,
    )

    return model