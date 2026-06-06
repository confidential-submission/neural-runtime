"""PyTorch datasets for the neural runtime calculator.

CalcStepDataset  — flat iteration over individual (screen_t, gesture, screen_t+1) triplets.
CalcSequenceDataset — loads whole sequences for replay evaluation.

Images are returned as float tensors in [-1, 1] (normalised by mean=0.5, std=0.5).
Gestures are returned as float tensors of shape (6,):
  [type_oh_0, type_oh_1, type_oh_2, x_norm, y_norm, dur_norm]
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from .manifest import read_manifest, read_sequence_steps

GESTURE_TYPE_TAP = 0
GESTURE_TYPE_SWIPE = 1
GESTURE_TYPE_LONG_PRESS = 2
NUM_GESTURE_TYPES = 3

_GESTURE_TYPE_MAP: dict[str, int] = {
    "tap": GESTURE_TYPE_TAP,
    "swipe": GESTURE_TYPE_SWIPE,
    "long_press": GESTURE_TYPE_LONG_PRESS,
}

_IMG_MEAN = (0.5, 0.5, 0.5)
_IMG_STD = (0.5, 0.5, 0.5)


def _build_transform(img_height: int, img_width: int) -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize((img_height, img_width), interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.ToTensor(),
        transforms.Normalize(mean=_IMG_MEAN, std=_IMG_STD),
    ])


def _encode_gesture(
    step: dict[str, Any],
    screen_width: int,
    screen_height: int,
    max_duration: float = 2.0,
) -> torch.Tensor:
    g = step["gesture"]
    gtype = _GESTURE_TYPE_MAP.get(g.get("type", "tap"), GESTURE_TYPE_TAP)
    type_oh = torch.zeros(NUM_GESTURE_TYPES)
    type_oh[gtype] = 1.0
    x_norm = float(g["x"]) / screen_width
    y_norm = float(g["y"]) / screen_height
    dur_norm = min(float(g.get("duration", 0.1)) / max_duration, 1.0)
    return torch.cat([type_oh, torch.tensor([x_norm, y_norm, dur_norm])])


class CalcStepDataset(Dataset):
    """Flat dataset over (screen_t, gesture, screen_t+1) triplets.

    Args:
        manifest_path: path to a JSONL manifest (each line = one sequence record).
        data_root:     base directory; sequence_dir values in the manifest are
                       resolved relative to this path.
        img_height:    target height after resize.
        img_width:     target width after resize.
        screen_width:  native screen width used for coordinate normalisation.
        screen_height: native screen height used for coordinate normalisation.
    """

    def __init__(
        self,
        manifest_path: str | Path,
        data_root: str | Path,
        img_height: int = 540,
        img_width: int = 960,
        screen_width: int = 1080,
        screen_height: int = 1920,
    ) -> None:
        self.data_root = Path(data_root)
        self.screen_width = screen_width
        self.screen_height = screen_height
        self.transform = _build_transform(img_height, img_width)

        sequences = read_manifest(manifest_path)
        self._steps: list[tuple[Path, dict[str, Any]]] = []
        for seq in sequences:
            seq_dir = self.data_root / seq["sequence_dir"]
            for step in read_sequence_steps(seq_dir):
                self._steps.append((seq_dir, step))

    def __len__(self) -> int:
        return len(self._steps)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        seq_dir, step = self._steps[idx]
        screen_t = self.transform(Image.open(seq_dir / step["input_screen"]).convert("RGB"))
        screen_t1 = self.transform(Image.open(seq_dir / step["output_screen"]).convert("RGB"))
        gesture = _encode_gesture(step, self.screen_width, self.screen_height)
        return screen_t, gesture, screen_t1


class CalcSequenceDataset(Dataset):
    """Loads whole interaction sequences for trajectory-level evaluation.

    Each item is a dict with:
      screens    — (T+1, 3, H, W) tensor of screen images
      gestures   — (T, 6) tensor of gesture descriptors
      sequence_id — str
    """

    def __init__(
        self,
        manifest_path: str | Path,
        data_root: str | Path,
        img_height: int = 540,
        img_width: int = 960,
        screen_width: int = 1080,
        screen_height: int = 1920,
    ) -> None:
        self.data_root = Path(data_root)
        self.screen_width = screen_width
        self.screen_height = screen_height
        self.transform = _build_transform(img_height, img_width)
        self._sequences = read_manifest(manifest_path)

    def __len__(self) -> int:
        return len(self._sequences)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        seq_meta = self._sequences[idx]
        seq_dir = self.data_root / seq_meta["sequence_dir"]
        steps = read_sequence_steps(seq_dir)

        # Build tensor of all screens: first input + all outputs
        screen_paths = [steps[0]["input_screen"]] + [s["output_screen"] for s in steps]
        screens = torch.stack([
            self.transform(Image.open(seq_dir / p).convert("RGB"))
            for p in screen_paths
        ])

        gestures = torch.stack([
            _encode_gesture(s, self.screen_width, self.screen_height)
            for s in steps
        ])

        return {
            "screens": screens,       # (T+1, 3, H, W)
            "gestures": gestures,     # (T, 6)
            "sequence_id": seq_meta["sequence_id"],
        }
