"""Evaluation script: runs all three evaluators on a trained checkpoint.

Produces:
  - OCR step accuracy
  - Trajectory accuracy + per-position accuracy curve
  - Latency profile (CPU / GPU / ONNX)

Usage:
    python evaluate.py --config config.yaml --checkpoint checkpoints/best.pt
    python evaluate.py --config config.yaml --checkpoint checkpoints/best.pt \\
                       --onnx exported/neural_runtime.onnx
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader

from data import CalcStepDataset, CalcSequenceDataset
from evaluate import OCRChecker, ReplayHarness, profile_all_backends
from model import NeuralRuntime


def load_model(checkpoint: str, mcfg: dict, device: torch.device) -> NeuralRuntime:
    model = NeuralRuntime(pretrained=False, d_gest=mcfg["d_gest"]).to(device)
    ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model


def run_ocr_accuracy(model, test_ds, device, cfg):
    """Compute step-level OCR accuracy on the test set."""
    ecfg = cfg["evaluation"]
    checker = OCRChecker(y0_frac=ecfg["display_y0"], y1_frac=ecfg["display_y1"])

    loader = DataLoader(test_ds, batch_size=1, shuffle=False, num_workers=2)
    preds, targets = [], []

    with torch.no_grad():
        for screen_t, gesture, screen_t1 in loader:
            pred = model(screen_t.to(device), gesture.to(device))
            preds.append(pred[0].cpu())
            targets.append(screen_t1[0])

    return checker.compute_accuracy(preds, targets)


def run_replay(model, seq_manifest, data_root, device, cfg):
    """Run the trajectory replay harness on the test sequences."""
    dcfg = cfg["data"]
    ecfg = cfg["evaluation"]

    seq_ds = CalcSequenceDataset(
        seq_manifest, data_root,
        img_height=dcfg["img_height"], img_width=dcfg["img_width"],
        screen_width=dcfg["native_width"], screen_height=dcfg["native_height"],
    )
    checker = OCRChecker(y0_frac=ecfg["display_y0"], y1_frac=ecfg["display_y1"])
    harness = ReplayHarness(model, checker, device)
    return harness.evaluate(seq_ds)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--onnx", default=None, help="Path to ONNX model for latency profiling")
    parser.add_argument("--no-replay", action="store_true", help="Skip trajectory replay (slow)")
    parser.add_argument("--output", default="eval_results.json")
    args = parser.parse_args()

    with open(args.config) as fh:
        cfg = yaml.safe_load(fh)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    model = load_model(args.checkpoint, cfg["model"], device)
    dcfg = cfg["data"]
    data_root = Path(dcfg.get("data_root", "data/raw"))

    results: dict = {}

    # --- OCR step accuracy ---
    print("\n[1/3] OCR step accuracy...")
    test_step_ds = CalcStepDataset(
        dcfg["test_manifest"], data_root,
        img_height=dcfg["img_height"], img_width=dcfg["img_width"],
        screen_width=dcfg["native_width"], screen_height=dcfg["native_height"],
    )
    ocr_stats = run_ocr_accuracy(model, test_step_ds, device, cfg)
    results["ocr"] = ocr_stats
    print(f"  step accuracy: {ocr_stats['accuracy']:.4f} ({ocr_stats['n_correct']}/{ocr_stats['n_total']})")

    # --- Trajectory replay ---
    if not args.no_replay:
        print("\n[2/3] Trajectory replay harness...")
        replay_stats = run_replay(model, dcfg["test_manifest"], data_root, device, cfg)
        results["replay"] = replay_stats
        print(f"  step accuracy:       {replay_stats['step_accuracy']:.4f}")
        print(f"  trajectory accuracy: {replay_stats['trajectory_accuracy']:.4f}")
    else:
        print("\n[2/3] Trajectory replay skipped.")

    # --- Latency profiling ---
    print("\n[3/3] Latency profiling...")
    ecfg = cfg["evaluation"]
    latency_results = profile_all_backends(
        model,
        onnx_path=args.onnx,
        img_height=dcfg["img_height"],
        img_width=dcfg["img_width"],
        n_warmup=ecfg["n_warmup"],
        n_eval=ecfg["n_eval"],
    )
    results["latency"] = latency_results
    for lr in latency_results:
        print(f"  {lr['backend']:20s}  p50={lr['p50_ms']:.1f}ms  p95={lr['p95_ms']:.1f}ms  p99={lr['p99_ms']:.1f}ms")

    # Write results
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as fh:
        json.dump(results, fh, indent=2)
    print(f"\nResults written to {out}")


if __name__ == "__main__":
    main()
