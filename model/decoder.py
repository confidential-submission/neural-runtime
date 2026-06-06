"""U-Net residual decoder.

Progressively upsamples from the FiLM-conditioned bottleneck back to the
input resolution, using skip connections from each encoder stage.  The final
layer outputs a 3-channel residual (tanh-activated), which is added to the
input screen to produce the predicted next screen.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class _ConvBnReLU(nn.Sequential):
    def __init__(self, in_ch: int, out_ch: int, kernel: int = 3, padding: int = 1) -> None:
        super().__init__(
            nn.Conv2d(in_ch, out_ch, kernel, padding=padding, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )


class DecoderBlock(nn.Module):
    """2× upsample → concat skip → double conv block.

    Args:
        in_ch:   channels arriving from the previous decoder stage.
        skip_ch: channels from the corresponding encoder skip connection (0 if none).
        out_ch:  output channels.
    """

    def __init__(self, in_ch: int, skip_ch: int, out_ch: int) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            _ConvBnReLU(in_ch + skip_ch, out_ch),
            _ConvBnReLU(out_ch, out_ch),
        )

    def forward(self, x: torch.Tensor, skip: torch.Tensor | None = None) -> torch.Tensor:
        x = F.interpolate(x, scale_factor=2.0, mode="bilinear", align_corners=False)
        if skip is not None:
            # Align spatial dims in case of odd-sized feature maps from integer divisions
            if x.shape[2:] != skip.shape[2:]:
                x = F.interpolate(x, size=skip.shape[2:], mode="bilinear", align_corners=False)
            x = torch.cat([x, skip], dim=1)
        return self.conv(x)


class UNetDecoder(nn.Module):
    """U-Net decoder that reconstructs the full-resolution residual image.

    Expected encoder feature shapes at training resolution H×W:
      c4   (B, 512, H/32, W/32) — bottleneck (after FiLM)
      c3   (B, 256, H/16, W/16)
      c2   (B, 128, H/8,  W/8)
      c1   (B,  64, H/4,  W/4)
      stem (B,  64, H/4,  W/4)

    Decoder channel plan (skip connections at encoder scales H/16, H/8, H/4):
      block4: (512+256)→256  @ H/16
      block3: (256+128)→128  @ H/8
      block2: (128+ 64)→ 64  @ H/4
      block1:       64 → 64  @ H/2   (no encoder skip — encoder jumps H/4→H/4)
      block0:       64 → 32  @ H     (no skip)
      final:        32 →  3  tanh    (residual)
    """

    def __init__(self) -> None:
        super().__init__()
        self.block4 = DecoderBlock(512, 256, 256)
        self.block3 = DecoderBlock(256, 128, 128)
        self.block2 = DecoderBlock(128,  64,  64)
        self.block1 = DecoderBlock( 64,   0,  64)
        self.block0 = DecoderBlock( 64,   0,  32)
        self.final = nn.Sequential(
            nn.Conv2d(32, 3, kernel_size=1),
            nn.Tanh(),
        )

    def forward(
        self,
        c4: torch.Tensor,
        c3: torch.Tensor,
        c2: torch.Tensor,
        c1: torch.Tensor,
    ) -> torch.Tensor:
        """Returns residual (B, 3, H, W) in [-1, 1]."""
        x = self.block4(c4, c3)
        x = self.block3(x, c2)
        x = self.block2(x, c1)
        x = self.block1(x)
        x = self.block0(x)
        return self.final(x)
