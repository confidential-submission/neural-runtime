"""Export a trained NeuralRuntime checkpoint to ONNX.

The exported model has two inputs:
  - screen:  float32 (B, 3, H, W) in [-1, 1]
  - gesture: float32 (B, 6)

And one output:
  - next_screen: float32 (B, 3, H, W) in [-1, 1]

Usage:
    python export.py --config config.yaml --checkpoint checkpoints/best.pt
    python export.py --config config.yaml --checkpoint checkpoints/best.pt \\
                     --output exported/neural_runtime.onnx
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
import yaml

from model import NeuralRuntime


def export_onnx(
    model: NeuralRuntime,
    output_path: str | Path,
    img_height: int,
    img_width: int,
    opset: int = 17,
    dynamic_batch: bool = True,
) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    model.eval()
    dummy_screen = torch.randn(1, 3, img_height, img_width)
    dummy_gesture = torch.rand(1, 6)

    dynamic_axes = None
    if dynamic_batch:
        dynamic_axes = {
            "screen": {0: "batch"},
            "gesture": {0: "batch"},
            "next_screen": {0: "batch"},
        }

    torch.onnx.export(
        model,
        (dummy_screen, dummy_gesture),
        str(output_path),
        input_names=["screen", "gesture"],
        output_names=["next_screen"],
        dynamic_axes=dynamic_axes,
        opset_version=opset,
        do_constant_folding=True,
    )
    print(f"Exported ONNX model to {output_path}")

    # Verify the exported graph loads cleanly
    import onnx
    onnx_model = onnx.load(str(output_path))
    onnx.checker.check_model(onnx_model)
    print("ONNX graph check passed.")

    size_mb = output_path.stat().st_size / 1e6
    print(f"Model size: {size_mb:.1f} MB")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", default=None, help="Override output path from config")
    args = parser.parse_args()

    with open(args.config) as fh:
        cfg = yaml.safe_load(fh)

    ecfg = cfg["export"]
    dcfg = cfg["data"]
    mcfg = cfg["model"]

    output_path = args.output or ecfg["output_path"]

    model = NeuralRuntime(pretrained=False, d_gest=mcfg["d_gest"])
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model"])

    export_onnx(
        model,
        output_path,
        img_height=dcfg["img_height"],
        img_width=dcfg["img_width"],
        opset=ecfg["opset_version"],
        dynamic_batch=ecfg["dynamic_batch"],
    )


if __name__ == "__main__":
    main()
