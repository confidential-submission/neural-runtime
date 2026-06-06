"""Screen encoder (ResNet-18 multi-scale) and gesture encoder (MLP).

Screen images are expected in [-1, 1]; the encoder applies ImageNet
normalisation internally so the pretrained ResNet-18 weights are used correctly.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torchvision.models as tvm
from torchvision.models import ResNet18_Weights

# Gesture type constants (must match data/dataset.py)
GESTURE_TYPE_TAP = 0
GESTURE_TYPE_SWIPE = 1
GESTURE_TYPE_LONG_PRESS = 2
NUM_GESTURE_TYPES = 3


class ScreenEncoder(nn.Module):
    """ResNet-18 feature pyramid with five output scales.

    Returns (stem, c1, c2, c3, c4):
      stem: (B,  64, H/4,  W/4)  — after conv1 + pool
      c1:   (B,  64, H/4,  W/4)  — after layer1
      c2:   (B, 128, H/8,  W/8)  — after layer2
      c3:   (B, 256, H/16, W/16) — after layer3
      c4:   (B, 512, H/32, W/32) — after layer4  (bottleneck)
    """

    def __init__(self, pretrained: bool = True) -> None:
        super().__init__()
        weights = ResNet18_Weights.DEFAULT if pretrained else None
        rn = tvm.resnet18(weights=weights)
        self.stem = nn.Sequential(rn.conv1, rn.bn1, rn.relu, rn.maxpool)
        self.layer1 = rn.layer1
        self.layer2 = rn.layer2
        self.layer3 = rn.layer3
        self.layer4 = rn.layer4
        # ImageNet normalisation applied to [0,1] input
        self.register_buffer(
            "pixel_mean",
            torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1),
        )
        self.register_buffer(
            "pixel_std",
            torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1),
        )

    def _normalize(self, x: torch.Tensor) -> torch.Tensor:
        x_01 = x * 0.5 + 0.5          # [-1,1] → [0,1]
        return (x_01 - self.pixel_mean) / self.pixel_std

    def forward(self, x: torch.Tensor):
        x = self._normalize(x)
        stem = self.stem(x)
        c1 = self.layer1(stem)
        c2 = self.layer2(c1)
        c3 = self.layer3(c2)
        c4 = self.layer4(c3)
        return stem, c1, c2, c3, c4


class GestureEncoder(nn.Module):
    """MLP that embeds a 6-dim gesture descriptor into a d_out-dim vector.

    Input layout (must match data/dataset.py _encode_gesture):
      [0:3]  — one-hot gesture type (tap / swipe / long_press)
      [3]    — x_norm  ∈ [0, 1]
      [4]    — y_norm  ∈ [0, 1]
      [5]    — dur_norm ∈ [0, 1]
    """

    INPUT_DIM: int = NUM_GESTURE_TYPES + 3  # 6

    def __init__(self, d_out: int = 256) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(self.INPUT_DIM, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, d_out),
            nn.ReLU(inplace=True),
        )

    def forward(self, g: torch.Tensor) -> torch.Tensor:
        """Args: g (B, 6)  → returns z (B, d_out)."""
        return self.net(g)
