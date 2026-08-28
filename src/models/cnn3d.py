# -*- coding: utf-8 -*-
"""
3D ResNet-50 (bottleneck blocks, BatchNorm) for binary classification of
rectal cancer lymph-node metastasis from 96^3 CT ROI volumes.

Architecture: conv7x7x7 stride-2 stem + Bottleneck stages [3, 4, 6, 3] + BN +
Kaiming init + global average pooling + Dropout + Linear(1 logit). The network
is trained from scratch (no external pretrained weights are required). With
the stride-(2,2,2) stem the activation volume is half that of a
MedicalNet-style topology, so fp32 training at batch size 8 fits in a 6 GB
consumer GPU.

Usage:
    from src.models.cnn3d import LegacyResNet3D50

    model = LegacyResNet3D50(num_classes=1, in_channels=1, dropout=0.5)
    x = torch.randn(2, 1, 96, 96, 96)   # (B, C, D, H, W), whole-volume z-scored
    logits = model(x)                   # (B, 1), raw logits (no sigmoid)
    # training: criterion = nn.BCEWithLogitsLoss()

Notes:
    - ``forward`` returns logits (no sigmoid); apply ``torch.sigmoid`` at
      inference to obtain probabilities.
    - The class name is kept identical to the internal research codebase so
      that released and internal checkpoints stay layout-compatible.
"""
from typing import List, Optional

import torch
import torch.nn as nn


class Bottleneck3D(nn.Module):
    """3D bottleneck residual block."""

    expansion = 4

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1,
                 downsample: Optional[nn.Module] = None):
        super().__init__()
        self.conv1 = nn.Conv3d(in_channels, out_channels, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm3d(out_channels)
        self.conv2 = nn.Conv3d(out_channels, out_channels, kernel_size=3,
                               stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm3d(out_channels)
        self.conv3 = nn.Conv3d(out_channels, out_channels * self.expansion,
                               kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm3d(out_channels * self.expansion)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        residual = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        if self.downsample is not None:
            residual = self.downsample(x)
        out += residual
        return self.relu(out)


class LegacyResNet3D50(nn.Module):
    """3D ResNet-50 with a single-logit classification head (BCEWithLogitsLoss)."""

    def __init__(self, num_classes: int = 1, in_channels: int = 1, dropout: float = 0.5):
        super().__init__()
        block = Bottleneck3D
        layers: List[int] = [3, 4, 6, 3]
        self.in_channels = 64

        self.conv1 = nn.Conv3d(in_channels, 64, kernel_size=7, stride=2,
                               padding=3, bias=False)
        self.bn1 = nn.BatchNorm3d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool3d(kernel_size=3, stride=2, padding=1)

        self.layer1 = self._make_layer(block, 64, layers[0])
        self.layer2 = self._make_layer(block, 128, layers[1], stride=2)
        self.layer3 = self._make_layer(block, 256, layers[2], stride=2)
        self.layer4 = self._make_layer(block, 512, layers[3], stride=2)

        self.avgpool = nn.AdaptiveAvgPool3d((1, 1, 1))
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(512 * block.expansion, num_classes)

        self._initialize_weights()

    def _make_layer(self, block, out_channels: int, blocks: int, stride: int = 1):
        downsample = None
        if stride != 1 or self.in_channels != out_channels * block.expansion:
            downsample = nn.Sequential(
                nn.Conv3d(self.in_channels, out_channels * block.expansion,
                          kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm3d(out_channels * block.expansion),
            )
        layers = [block(self.in_channels, out_channels, stride, downsample)]
        self.in_channels = out_channels * block.expansion
        for _ in range(1, blocks):
            layers.append(block(self.in_channels, out_channels))
        return nn.Sequential(*layers)

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv3d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm3d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        x = self.layer4(self.layer3(self.layer2(self.layer1(x))))
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return self.fc(self.dropout(x))  # [B, 1] logits


if __name__ == "__main__":
    m = LegacyResNet3D50(num_classes=1)
    n = sum(p.numel() for p in m.parameters())
    print("LegacyResNet3D50 params: %.2fM" % (n / 1e6))
    x = torch.randn(2, 1, 96, 96, 96)
    print("fwd:", m(x).shape)
