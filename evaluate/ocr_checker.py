"""OCR semantic accuracy checker (Section 4.3 of the paper).

Uses Tesseract to extract digit / operator strings from the calculator display
region, then computes exact-match accuracy between predicted and ground-truth
screens.

Metric (Equation 3):
    AccuracyOCR = # correctly extracted predictions / # total predictions
"""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import pytesseract
import torch
from PIL import Image


_TESSERACT_CONFIG = "--psm 6 -c tessedit_char_whitelist=0123456789.+-*/=()E "


def _tensor_to_pil(t: torch.Tensor) -> Image.Image:
    """Convert a (3, H, W) tensor in [-1, 1] to a PIL RGB image."""
    arr = ((t.cpu().float() * 0.5 + 0.5).clamp(0, 1).permute(1, 2, 0).numpy() * 255).astype(np.uint8)
    return Image.fromarray(arr)


def extract_display_text(
    image: torch.Tensor | Image.Image | np.ndarray,
    y0_frac: float = 0.02,
    y1_frac: float = 0.20,
    x0_frac: float = 0.0,
    x1_frac: float = 1.0,
) -> str:
    """Crop the display region and run OCR; returns the stripped string."""
    if isinstance(image, torch.Tensor):
        pil = _tensor_to_pil(image)
    elif isinstance(image, np.ndarray):
        pil = Image.fromarray(image)
    else:
        pil = image

    W, H = pil.size
    left   = int(x0_frac * W)
    right  = int(x1_frac * W)
    top    = int(y0_frac * H)
    bottom = int(y1_frac * H)

    crop = pil.crop((left, top, right, bottom))
    # Upscale helps Tesseract on small crops
    crop = crop.resize((crop.width * 2, crop.height * 2), Image.LANCZOS)
    text = pytesseract.image_to_string(crop, config=_TESSERACT_CONFIG)
    return text.strip()


class OCRChecker:
    """Evaluates step-level OCR semantic accuracy on a set of (pred, gt) pairs.

    Args:
        y0_frac: normalised top edge of display region.
        y1_frac: normalised bottom edge of display region.
    """

    def __init__(self, y0_frac: float = 0.02, y1_frac: float = 0.20) -> None:
        self.y0_frac = y0_frac
        self.y1_frac = y1_frac

    def check_step(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
    ) -> bool:
        """Return True iff the OCR text of pred matches that of target."""
        pred_text = extract_display_text(pred, self.y0_frac, self.y1_frac)
        gt_text = extract_display_text(target, self.y0_frac, self.y1_frac)
        return pred_text == gt_text

    def compute_accuracy(
        self,
        preds: Sequence[torch.Tensor],
        targets: Sequence[torch.Tensor],
    ) -> dict[str, float]:
        """Compute AccuracyOCR over a list of (pred, target) screen pairs.

        Returns dict with keys: accuracy, n_correct, n_total.
        """
        n_correct = 0
        n_total = len(preds)
        for pred, gt in zip(preds, targets):
            if self.check_step(pred, gt):
                n_correct += 1
        return {
            "accuracy": n_correct / max(n_total, 1),
            "n_correct": n_correct,
            "n_total": n_total,
        }
