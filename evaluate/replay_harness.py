"""Trajectory replay harness (Section 4.3 of the paper).

Replays recorded gesture sequences step-by-step through the neural runtime.
At each step the model's predicted screen becomes the input for the next step,
exposing the compounding-error effect described in Section 5.

Metrics (Equations 3 & 4):
    per-step  AccuracyOCR at each sequence position t
    TrajectoryAcc = # fully-matched trajectories / # total trajectories
"""
from __future__ import annotations

from typing import Any

import numpy as np
import torch
from tqdm import tqdm

from .ocr_checker import OCRChecker


class ReplayHarness:
    """Evaluates a NeuralRuntime model by replaying full interaction sequences.

    Args:
        model:      NeuralRuntime instance (already on the correct device).
        ocr_checker: OCRChecker instance.
        device:     torch device.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        ocr_checker: OCRChecker,
        device: torch.device,
    ) -> None:
        self.model = model
        self.ocr = ocr_checker
        self.device = device

    @torch.no_grad()
    def replay_sequence(
        self,
        screens: torch.Tensor,
        gestures: torch.Tensor,
    ) -> dict[str, Any]:
        """Replay one sequence and return per-step results.

        Args:
            screens:  (T+1, 3, H, W) ground-truth screen tensor in [-1, 1]
            gestures: (T, 6) gesture tensor
        Returns:
            dict with:
              step_correct: list[bool] length T
              psnr_per_step: list[float] length T
              trajectory_correct: bool
        """
        self.model.eval()
        T = gestures.shape[0]
        step_correct: list[bool] = []
        psnr_list: list[float] = []

        current_screen = screens[0:1].to(self.device)  # (1, 3, H, W)

        for t in range(T):
            g = gestures[t:t+1].to(self.device)
            pred = self.model(current_screen, g)          # (1, 3, H, W)
            gt = screens[t + 1:t + 2].to(self.device)

            correct = self.ocr.check_step(pred[0], gt[0])
            step_correct.append(correct)

            mse = ((pred - gt) ** 2).mean().item()
            psnr = 10 * np.log10(4.0 / max(mse, 1e-10))  # range is [-1,1], so max² = 4
            psnr_list.append(float(psnr))

            # Feed model output as next input (autoregressive rollout)
            current_screen = pred

        return {
            "step_correct": step_correct,
            "psnr_per_step": psnr_list,
            "trajectory_correct": all(step_correct),
        }

    def evaluate(
        self,
        dataset,
        max_sequences: int | None = None,
    ) -> dict[str, Any]:
        """Run the replay harness over a CalcSequenceDataset.

        Returns aggregate stats matching Figure 7a of the paper.
        """
        n = min(len(dataset), max_sequences) if max_sequences else len(dataset)

        all_traj_correct: list[bool] = []
        # Accumulate per-position correctness for the accuracy-vs-length curve
        position_correct: dict[int, list[bool]] = {}
        total_steps = 0
        total_correct = 0

        for idx in tqdm(range(n), desc="Replay"):
            item = dataset[idx]
            screens = item["screens"]   # (T+1, 3, H, W)
            gestures = item["gestures"] # (T, 6)

            result = self.replay_sequence(screens, gestures)

            all_traj_correct.append(result["trajectory_correct"])
            for pos, ok in enumerate(result["step_correct"]):
                position_correct.setdefault(pos, []).append(ok)
                total_steps += 1
                total_correct += int(ok)

        step_accuracy = total_correct / max(total_steps, 1)
        trajectory_accuracy = sum(all_traj_correct) / max(len(all_traj_correct), 1)

        per_position = {
            pos: float(np.mean(vals))
            for pos, vals in sorted(position_correct.items())
        }

        return {
            "step_accuracy": step_accuracy,
            "trajectory_accuracy": trajectory_accuracy,
            "per_position_accuracy": per_position,
            "n_sequences": n,
        }
