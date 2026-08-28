# -*- coding: utf-8 -*-
"""
Tabular MLP (RadMLP) for binary classification of rectal cancer lymph-node
metastasis. Used identically for the radiomics branch (input = LASSO-selected
subset of the 107 PyRadiomics features) and for the clinical branch (input =
LASSO-selected subset of the 13 clinical fields).

Design notes:
- Features must be standardized with a StandardScaler fitted only on the
  fold-training subset (leakage-free); scaling is handled by the
  training/prediction scripts, not by this module.
- Architecture: in_dim -> [Linear -> BatchNorm1d -> ReLU -> Dropout] x len(hidden)
  -> Linear(hidden[-1] -> num_classes). BatchNorm1d stabilizes training on
  small samples; Dropout limits overfitting.
- The parameter count is tiny (~8K with defaults), so CPU training takes
  seconds to minutes and no GPU is required.

Usage:
    from src.models.mlp import RadMLP

    model = RadMLP(in_dim=107, hidden=(64, 32), dropout=0.3, num_classes=1)
    x = torch.randn(8, 107)      # (B, in_dim), already standardized
    logits = model(x)            # (B, 1), raw logits (no sigmoid)
    # training: criterion = nn.BCEWithLogitsLoss()

Notes:
    - ``forward`` returns logits; apply ``torch.sigmoid`` at inference.
      Same output convention as the CNN branches.
    - In eval mode BatchNorm1d uses running statistics, so inference works
      with any batch size (including a single sample).
"""
import torch
import torch.nn as nn


class RadMLP(nn.Module):
    """MLP binary classifier for tabular (radiomics / clinical) features.

    Args:
        in_dim (int):        input feature dimension. Default 107.
        hidden (tuple[int]): hidden layer widths; each is followed by
                             BN + ReLU + Dropout. Default (64, 32).
        dropout (float):     dropout probability of each hidden layer. Default 0.3.
        num_classes (int):   output logit dimension; 1 for binary. Default 1.

    Input:  float tensor (B, in_dim), preferably standardized.
    Output: logits (B, num_classes), no sigmoid applied.
    """

    def __init__(self, in_dim=107, hidden=(64, 32), dropout=0.3, num_classes=1):
        super().__init__()
        self.in_dim = in_dim
        self.hidden = tuple(hidden)
        self.num_classes = num_classes

        layers = []
        prev = in_dim
        for h in self.hidden:
            layers += [
                nn.Linear(prev, h),
                nn.BatchNorm1d(h),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout),
            ]
            prev = h
        layers.append(nn.Linear(prev, num_classes))   # classification head (logits)
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        """x: (B, in_dim) -> (B, num_classes) logits"""
        return self.net(x)
