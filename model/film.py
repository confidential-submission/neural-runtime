"""Feature-wise Linear Modulation (FiLM).

Implements: h̃ = γ(z) ⊙ h + β(z)
as described in Perez et al. (2018), "FiLM: Visual Reasoning with a General
Conditioning Layer".
"""
from __future__ import annotations

import torch
import torch.nn as nn


class FiLMLayer(nn.Module):
    """Conditions a spatial feature map h on an embedding z.

    Args:
        d_gest: dimensionality of the gesture embedding z.
        d_feat: number of channels in the feature map h (= C).
    """

    def __init__(self, d_gest: int, d_feat: int) -> None:
        super().__init__()
        self.gamma_proj = nn.Linear(d_gest, d_feat)
        self.beta_proj = nn.Linear(d_gest, d_feat)
        # Identity initialisation: γ ≈ 1, β ≈ 0 at the start of training,
        # so the model behaves like a plain visual encoder before conditioning kicks in.
        nn.init.zeros_(self.gamma_proj.weight)
        nn.init.ones_(self.gamma_proj.bias)
        nn.init.zeros_(self.beta_proj.weight)
        nn.init.zeros_(self.beta_proj.bias)

    def forward(self, h: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        """
        Args:
            h: (B, C, H, W) feature map
            z: (B, d_gest) gesture embedding
        Returns:
            h̃: (B, C, H, W) conditioned feature map
        """
        gamma = self.gamma_proj(z).unsqueeze(-1).unsqueeze(-1)  # (B, C, 1, 1)
        beta = self.beta_proj(z).unsqueeze(-1).unsqueeze(-1)
        return gamma * h + beta
