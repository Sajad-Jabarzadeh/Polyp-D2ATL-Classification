from __future__ import annotations

import math
from typing import Dict

import torch
import torch.nn as nn
import torch.utils.model_zoo as model_zoo


__all__ = [
    "Bottle2neck",
    "Res2Net",
    "res2net50_v1b",
    "res2net101_v1b",
    "res2net50_v1b_26w_4s",
    "res2net101_v1b_26w_4s",
]


MODEL_URLS: Dict[str, str] = {
    "res2net50_v1b_26w_4s": "https://shanghuagao.oss-cn-beijing.aliyuncs.com/res2net/res2net50_v1b_26w_4s-3cf99910.pth",
    "res2net101_v1b_26w_4s": "https://shanghuagao.oss-cn-beijing.aliyuncs.com/res2net/res2net101_v1b_26w_4s-0812c246.pth",
}


class Bottle2neck(nn.Module):
    expansion = 4

    def __init__(
        self,
        inplanes: int,
        planes: int,
        stride: int = 1,
        downsample: nn.Module | None = None,
        base_width: int = 26,
        scale: int = 4,
        stype: str = "normal",
    ) -> None:
        super().__init__()

        width = int(math.floor(planes * (base_width / 64.0)))

        self.conv1 = nn.Conv2d(inplanes, width * scale, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(width * scale)

        self.nums = 1 if scale == 1 else scale - 1
        self.stype = stype
        self.scale = scale
        self.width = width

        if stype == "stage":
            self.pool = nn.AvgPool2d(kernel_size=3, stride=stride, padding=1)

        self.convs = nn.ModuleList(
            [
                nn.Conv2d(
                    width,
                    width,
                    kernel_size=3,
                    stride=stride,
                    padding=1,
                    bias=False,
                )
                for _ in range(self.nums)
            ]
        )

        self.bns = nn.ModuleList(
            [nn.BatchNorm2d(width) for _ in range(self.nums)]
        )

        self.conv3 = nn.Conv2d(
            width * scale,
            planes * self.expansion,
            kernel_size=1,
            bias=False,
        )
        self.bn3 = nn.BatchNorm2d(planes * self.expansion)

        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x

        out = self.relu(self.bn1(self.conv1(x)))
        spx = torch.split(out, self.width, dim=1)

        for i in range(self.nums):
            if i == 0 or self.stype == "stage":
                sp = spx[i]
            else:
                sp = sp + spx[i]

            sp = self.relu(self.bns[i](self.convs[i](sp)))
            out = sp if i == 0 else torch.cat((out, sp), dim=1)

        if self.scale != 1 and self.stype == "normal":
            out = torch.cat((out, spx[self.nums]), dim=1)
        elif self.scale != 1 and self.stype == "stage":
            out = torch.cat((out, self.pool(spx[self.nums])), dim=1)

        out = self.bn3(self.conv3(out))

        if self.downsample is not None:
            residual = self.downsample(x)

        out = self.relu(out + residual)
        return out


class Res2Net(nn.Module):
    def __init__(
        self,
        block: type[Bottle2neck],
        layers: list[int],
        base_width: int = 26,
        scale: int = 4,
        num_classes: int = 1000,
    ) -> None:
        super().__init__()

        self.inplanes = 64
        self.base_width = base_width
        self.scale = scale

        self.conv1 = nn.Sequential(
            nn.Conv2d(3, 32, 3, 2, 1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, 3, 1, 1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 3, 1, 1, bias=False),
        )

        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        self.layer1 = self._make_layer(block, 64, layers[0])
        self.layer2 = self._make_layer(block, 128, layers[1], stride=2)
        self.layer3 = self._make_layer(block, 256, layers[2], stride=2)
        self.layer4 = self._make_layer(block, 512, layers[3], stride=2)

        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(512 * block.expansion, num_classes)

        self._initialize_weights()

    def _make_layer(
        self,
        block: type[Bottle2neck],
        planes: int,
        blocks: int,
        stride: int = 1,
    ) -> nn.Sequential:
        downsample = None

        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                nn.AvgPool2d(
                    kernel_size=stride,
                    stride=stride,
                    ceil_mode=True,
                    count_include_pad=False,
                ),
                nn.Conv2d(
                    self.inplanes,
                    planes * block.expansion,
                    kernel_size=1,
                    stride=1,
                    bias=False,
                ),
                nn.BatchNorm2d(planes * block.expansion),
            )

        layers = [
            block(
                self.inplanes,
                planes,
                stride,
                downsample=downsample,
                stype="stage",
                base_width=self.base_width,
                scale=self.scale,
            )
        ]

        self.inplanes = planes * block.expansion

        for _ in range(1, blocks):
            layers.append(
                block(
                    self.inplanes,
                    planes,
                    base_width=self.base_width,
                    scale=self.scale,
                )
            )

        return nn.Sequential(*layers)

    def _initialize_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(
                    module.weight,
                    mode="fan_out",
                    nonlinearity="relu",
                )
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.constant_(module.weight, 1)
                nn.init.constant_(module.bias, 0)

    def forward_features(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        f3 = self.layer3(x)
        f4 = self.layer4(f3)

        return f3, f4

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, x = self.forward_features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return x


def _load_imagenet_weights(model: nn.Module, url_key: str) -> None:
    state_dict = model_zoo.load_url(MODEL_URLS[url_key])
    model.load_state_dict(state_dict)


def res2net50_v1b(pretrained: bool = False, **kwargs) -> Res2Net:
    model = Res2Net(
        Bottle2neck,
        [3, 4, 6, 3],
        base_width=26,
        scale=4,
        **kwargs,
    )

    if pretrained:
        _load_imagenet_weights(model, "res2net50_v1b_26w_4s")

    return model


def res2net101_v1b(pretrained: bool = False, **kwargs) -> Res2Net:
    model = Res2Net(
        Bottle2neck,
        [3, 4, 23, 3],
        base_width=26,
        scale=4,
        **kwargs,
    )

    if pretrained:
        _load_imagenet_weights(model, "res2net101_v1b_26w_4s")

    return model


def res2net50_v1b_26w_4s(pretrained: bool = False, **kwargs) -> Res2Net:
    return res2net50_v1b(pretrained=pretrained, **kwargs)


def res2net101_v1b_26w_4s(pretrained: bool = False, **kwargs) -> Res2Net:
    return res2net101_v1b(pretrained=pretrained, **kwargs)