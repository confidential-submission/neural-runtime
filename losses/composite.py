"""Composite training loss (Equation 2 of the paper).

L = ‖Ŝ_{t+1} - S_{t+1}‖₁
  + λ₁ · L_SSIM(Ŝ, S)
  + λ₂ · ‖φ(Ŝ) - φ(S)‖²   [VGG perceptual]
  + λ₃ · L_OCR              [display-region proxy; set λ₃=0 to disable]

All tensors are assumed to be in [-1, 1] range.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tvm
from torchvision.models import VGG16_Weights


# ---------------------------------------------------------------------------
# SSIM
# ---------------------------------------------------------------------------

def _gaussian_kernel(size: int, sigma: float, device: torch.device) -> torch.Tensor:
    coords = torch.arange(size, dtype=torch.float32, device=device) - size // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g /= g.sum()
    return g.outer(g)


def ssim_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    window_size: int = 11,
    sigma: float = 1.5,
    C1: float = 0.01 ** 2,
    C2: float = 0.03 ** 2,
) -> torch.Tensor:
    """Returns 1 - mean_SSIM (lower is better, for use as a loss).

    Expects pred / target in [-1, 1]; internally rescaled to [0, 1] for SSIM.
    """
    B, C, H, W = pred.shape
    pred_01 = pred * 0.5 + 0.5
    target_01 = target * 0.5 + 0.5

    kernel = _gaussian_kernel(window_size, sigma, pred.device)
    kernel = kernel.unsqueeze(0).unsqueeze(0).expand(C, 1, -1, -1)

    pad = window_size // 2

    def _conv(x: torch.Tensor) -> torch.Tensor:
        return F.conv2d(x, kernel, padding=pad, groups=C)

    mu1 = _conv(pred_01)
    mu2 = _conv(target_01)
    mu1_sq, mu2_sq, mu12 = mu1 * mu1, mu2 * mu2, mu1 * mu2

    sigma1_sq = _conv(pred_01 * pred_01) - mu1_sq
    sigma2_sq = _conv(target_01 * target_01) - mu2_sq
    sigma12 = _conv(pred_01 * target_01) - mu12

    num = (2 * mu12 + C1) * (2 * sigma12 + C2)
    den = (mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2)
    ssim_map = num / den.clamp(min=1e-8)
    return 1.0 - ssim_map.mean()


# ---------------------------------------------------------------------------
# VGG Perceptual Loss
# ---------------------------------------------------------------------------

class PerceptualLoss(nn.Module):
    """L² distance in relu3_3 feature space of a frozen VGG-16."""

    def __init__(self) -> None:
        super().__init__()
        vgg = tvm.vgg16(weights=VGG16_Weights.DEFAULT)
        # VGG16.features indices 0–15 include up to relu3_3
        self.features = vgg.features[:16]
        for p in self.parameters():
            p.requires_grad_(False)
        self.register_buffer(
            "mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        )
        self.register_buffer(
            "std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        )

    def _preprocess(self, x: torch.Tensor) -> torch.Tensor:
        """[-1,1] → ImageNet-normalised."""
        return (x * 0.5 + 0.5 - self.mean) / self.std

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return F.mse_loss(
            self.features(self._preprocess(pred)),
            self.features(self._preprocess(target)),
        )


# ---------------------------------------------------------------------------
# Display-region OCR proxy loss
# ---------------------------------------------------------------------------

class DisplayRegionLoss(nn.Module):
    """Pixel-level L1 loss restricted to the calculator display area.

    This is a lightweight proxy for the OCR-aware loss described in the paper.
    It up-weights reconstruction accuracy in the region where digits are rendered
    without requiring a differentiable OCR engine during training.

    Args:
        y0_frac: normalised top edge of display region.
        y1_frac: normalised bottom edge of display region.
    """

    def __init__(self, y0_frac: float = 0.02, y1_frac: float = 0.20) -> None:
        super().__init__()
        self.y0_frac = y0_frac
        self.y1_frac = y1_frac

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        H = pred.shape[2]
        y0 = int(self.y0_frac * H)
        y1 = int(self.y1_frac * H)
        return F.l1_loss(pred[:, :, y0:y1, :], target[:, :, y0:y1, :])


# ---------------------------------------------------------------------------
# Composite Loss
# ---------------------------------------------------------------------------

class CompositeLoss(nn.Module):
    """Combines all loss terms as described in Equation 2 of the paper.

    Args:
        lambda_ssim:        weight for SSIM term (λ₁).
        lambda_perceptual:  weight for VGG perceptual term (λ₂).
        lambda_ocr:         weight for display-region OCR proxy term (λ₃);
                            set to 0 to disable.
        display_y0:         top of display crop (normalised, for OCR term).
        display_y1:         bottom of display crop (normalised, for OCR term).
    """

    def __init__(
        self,
        lambda_ssim: float = 0.1,
        lambda_perceptual: float = 0.01,
        lambda_ocr: float = 0.05,
        display_y0: float = 0.02,
        display_y1: float = 0.20,
    ) -> None:
        super().__init__()
        self.lambda_ssim = lambda_ssim
        self.lambda_perceptual = lambda_perceptual
        self.lambda_ocr = lambda_ocr
        self.perceptual = PerceptualLoss() if lambda_perceptual > 0 else None
        self.display_loss = DisplayRegionLoss(display_y0, display_y1) if lambda_ocr > 0 else None

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """
        Returns:
            total: scalar loss
            breakdown: dict mapping term name → scalar tensor (for logging)
        """
        l1 = F.l1_loss(pred, target)
        lssim = ssim_loss(pred, target)
        total = l1 + self.lambda_ssim * lssim

        breakdown = {"l1": l1.detach(), "ssim": lssim.detach()}

        if self.perceptual is not None:
            lperc = self.perceptual(pred, target)
            total = total + self.lambda_perceptual * lperc
            breakdown["perceptual"] = lperc.detach()

        if self.display_loss is not None:
            locr = self.display_loss(pred, target)
            total = total + self.lambda_ocr * locr
            breakdown["ocr_proxy"] = locr.detach()

        breakdown["total"] = total.detach()
        return total, breakdown
