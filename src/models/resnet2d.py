# -*- coding: utf-8 -*-
"""
2D ResNet-18 (torchvision backbone + ImageNet pretraining) for binary
classification of rectal cancer lymph-node metastasis. Shared by the
single-slice 2D branch (center axial slice, channel repeated x3) and the
triplanar branch (axial/coronal/sagittal planes as the 3 channels).

Design notes:
- Input is a (B, 3, 224, 224) ROI in [0, 1]. The 3 input channels match the
  ImageNet RGB layout, so conv1 (7x7, 3->64) needs no modification and the
  pretrained weights transfer in full, including the first layer.
- Only the final fc head is replaced: Dropout -> Linear(512 -> num_classes).
  The original ImageNet Linear(512 -> 1000) weights are discarded together
  with the head (the new head stays randomly initialized); the backbone loads
  the pretrained weights.
- With pretrained=True the ImageNet1K_V1 weights are loaded from the local
  torchvision cache or downloaded; on any failure (offline / timeout) the
  code falls back to training from scratch and prints a warning instead of
  aborting.

Usage:
    from src.models.resnet2d import ResNet2D

    model = ResNet2D(num_classes=1, in_channels=3, dropout=0.5, pretrained=True)
    x = torch.randn(2, 3, 224, 224)   # (B, C, H, W), value range [0, 1]
    logits = model(x)                 # (B, 1), raw logits (no sigmoid)
    # training: criterion = nn.BCEWithLogitsLoss()

Notes:
    - ``forward`` returns logits; apply ``torch.sigmoid`` at inference.
      Same output convention as the 3D branch.
    - The backbone uses BatchNorm2d with ImageNet pretrained statistics;
      224x224 inputs with batch size >= 8 keep BN behaviour stable.
"""
import torch
import torch.nn as nn
from torchvision import models as _tvm
from torchvision.models import ResNet18_Weights


class ResNet2D(nn.Module):
    """2D ResNet-18 binary classifier (torchvision resnet18 backbone).

    Args:
        num_classes (int):  output logit dimension; 1 for binary. Default 1.
        in_channels (int):  input channels; 3 matches the ImageNet layout so
                            conv1 is reused unchanged. Default 3.
        dropout (float):    dropout probability in the classification head.
                            Default 0.5.
        pretrained (bool):  load ImageNet1K_V1 backbone weights. On download
                            failure the model falls back to random init
                            (with a printed warning). Default True.

    Input:  float tensor (B, in_channels, 224, 224), value range [0, 1].
    Output: logits (B, num_classes), no sigmoid applied.
    """

    def __init__(self, num_classes=1, in_channels=3, dropout=0.5,
                 pretrained=True):
        super().__init__()
        self.num_classes = num_classes
        self.in_channels = in_channels

        weights = None
        if pretrained:
            try:
                # prefer the local cache; download if absent (failure -> except)
                weights = ResNet18_Weights.IMAGENET1K_V1
                backbone = _tvm.resnet18(weights=weights)
                print("[ResNet2D] ImageNet1K_V1 pretrained weights loaded")
            except Exception as e:  # offline / timeout / checksum failure
                print(f"[ResNet2D] WARNING: pretrained weight loading failed "
                      f"({type(e).__name__}: {e}); falling back to random init")
                backbone = _tvm.resnet18(weights=None)
        else:
            backbone = _tvm.resnet18(weights=None)

        # conv1 channel adaptation: in_channels == 3 matches ImageNet and is
        # kept as-is; for other channel counts the first layer is rebuilt and
        # pretrained weights are averaged over the channel dimension.
        if in_channels != 3:
            old_conv = backbone.conv1
            new_conv = nn.Conv2d(in_channels, old_conv.out_channels,
                                 kernel_size=old_conv.kernel_size,
                                 stride=old_conv.stride,
                                 padding=old_conv.padding, bias=False)
            if weights is not None:
                with torch.no_grad():
                    new_conv.weight.copy_(
                        old_conv.weight.mean(dim=1, keepdim=True)
                        .repeat(1, in_channels, 1, 1) / in_channels * 3.0)
            backbone.conv1 = new_conv
            print(f"[ResNet2D] conv1 rebuilt for in_channels={in_channels}")

        # replace the classification head: Dropout -> Linear(512 -> num_classes)
        in_features = backbone.fc.in_features  # 512
        backbone.fc = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(in_features, num_classes),
        )

        self.backbone = backbone

    def forward(self, x):
        """x: (B, in_channels, 224, 224) -> (B, num_classes) logits"""
        return self.backbone(x)


if __name__ == "__main__":
    # quick self-check: instantiate + CPU forward shape + parameter count
    import time

    for pt in (True, False):
        model = ResNet2D(num_classes=1, in_channels=3, dropout=0.5,
                         pretrained=pt)
        model.eval()
        x = torch.randn(2, 3, 224, 224)
        t0 = time.perf_counter()
        with torch.no_grad():
            y = model(x)
        dt = (time.perf_counter() - t0) * 1000
        n_params = sum(p.numel() for p in model.parameters())
        assert y.shape == (2, 1), f"unexpected output shape: {y.shape}"
        print(f"[ResNet2D pretrained={pt}] in {tuple(x.shape)} -> out {tuple(y.shape)} | "
              f"CPU forward {dt:.0f} ms | params {n_params/1e6:.2f} M")
    print("[self-test] ResNet2D OK")
