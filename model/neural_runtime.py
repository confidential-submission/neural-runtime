"""NeuralRuntime: full per-step screen-transition model.

Architecture (Figure 5 of the paper):

  screen_t  ──► ScreenEncoder ──► (stem, c1, c2, c3, c4)
                                              │
  gesture_t ──► GestureEncoder ──► z ──► FiLM(c4, z) ──► c4̃
                                              │
                             UNetDecoder(c4̃, c3, c2, c1, stem) ──► residual
                                                                         │
  screen_t ────────────────────────────────────────────────────────► + ──► clamp(-1,1) ──► ŝ_{t+1}

The model is strictly per-step: no hidden state is carried between calls.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .encoder import ScreenEncoder, GestureEncoder
from .film import FiLMLayer
from .decoder import UNetDecoder


class NeuralRuntime(nn.Module):
    """Screen × gesture → next screen (per-step, no recurrence).

    Args:
        pretrained: initialise the ResNet-18 screen encoder from ImageNet weights.
        d_gest:     gesture embedding dimension.
    """

    def __init__(self, pretrained: bool = True, d_gest: int = 256) -> None:
        super().__init__()
        self.screen_enc = ScreenEncoder(pretrained=pretrained)
        self.gesture_enc = GestureEncoder(d_out=d_gest)
        self.film = FiLMLayer(d_gest=d_gest, d_feat=512)
        self.decoder = UNetDecoder()

    def forward(
        self,
        screen: torch.Tensor,
        gesture: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            screen:  (B, 3, H, W) current screen in [-1, 1]
            gesture: (B, 6) gesture descriptor
        Returns:
            next_screen: (B, 3, H, W) predicted next screen in [-1, 1]
        """
        _, c1, c2, c3, c4 = self.screen_enc(screen)
        z = self.gesture_enc(gesture)
        c4_cond = self.film(c4, z)
        residual = self.decoder(c4_cond, c3, c2, c1)
        return torch.clamp(screen + residual, -1.0, 1.0)

    @torch.no_grad()
    def predict(
        self,
        screen: torch.Tensor,
        gesture: torch.Tensor,
    ) -> torch.Tensor:
        """Inference wrapper; ensures eval mode and no-grad."""
        training_before = self.training
        self.eval()
        out = self(screen, gesture)
        self.train(training_before)
        return out
