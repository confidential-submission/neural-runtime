"""Android emulator data collection pipeline.

Drives the AOSP Calculator via ADB to produce (screen_t, gesture, screen_t+1)
interaction triplets, then writes them to a structured dataset directory.

Usage:
    python -m data.generate --config config.yaml

Requirements:
  - Android Studio emulator running with the AOSP calculator installed.
  - `adb` available on PATH and the target serial in $ANDROID_SERIAL or config.
"""
from __future__ import annotations

import argparse
import io
import json
import random
import subprocess
import time
from pathlib import Path
from typing import Any

import yaml
from PIL import Image

from .manifest import write_sequence_steps, split_and_write_manifests


# ---------------------------------------------------------------------------
# ADB helpers
# ---------------------------------------------------------------------------

class ADBClient:
    def __init__(self, serial: str) -> None:
        self.serial = serial
        self._base = ["adb", "-s", serial]

    def _run(self, args: list[str], **kw) -> subprocess.CompletedProcess:
        return subprocess.run(self._base + args, check=True, **kw)

    def screencap(self) -> Image.Image:
        """Capture the current screen and return as a PIL Image."""
        result = self._run(
            ["exec-out", "screencap", "-p"],
            capture_output=True,
        )
        return Image.open(io.BytesIO(result.stdout)).convert("RGB")

    def tap(self, x: int, y: int) -> None:
        self._run(["shell", "input", "tap", str(x), str(y)])

    def swipe(self, x0: int, y0: int, x1: int, y1: int, duration_ms: int = 200) -> None:
        self._run(["shell", "input", "swipe",
                   str(x0), str(y0), str(x1), str(y1), str(duration_ms)])

    def long_press(self, x: int, y: int, duration_ms: int = 800) -> None:
        self._run(["shell", "input", "swipe",
                   str(x), str(y), str(x), str(y), str(duration_ms)])

    def start_activity(self, package: str, activity: str) -> None:
        self._run(["shell", "am", "start", "-n", f"{package}/{activity}"])

    def force_stop(self, package: str) -> None:
        self._run(["shell", "am", "force-stop", package])

    def wait_for_device(self) -> None:
        subprocess.run(self._base + ["wait-for-device"], check=True)


# ---------------------------------------------------------------------------
# Session
# ---------------------------------------------------------------------------

class CalculatorSession:
    """Records one interaction sequence from a running AOSP Calculator."""

    def __init__(
        self,
        adb: ADBClient,
        button_layout: dict[str, list[int]],
        package: str,
        activity: str,
        tap_delay_ms: int = 150,
    ) -> None:
        self.adb = adb
        self.button_layout = button_layout
        self.buttons = list(button_layout.keys())
        self.package = package
        self.activity = activity
        self.tap_delay_s = tap_delay_ms / 1000.0

    def reset(self) -> None:
        self.adb.force_stop(self.package)
        time.sleep(0.5)
        self.adb.start_activity(self.package, self.activity)
        time.sleep(1.0)

    def record(
        self,
        seq_len: int,
        seq_id: str,
        out_dir: Path,
        rng: random.Random,
    ) -> list[dict[str, Any]]:
        """Record `seq_len` interaction steps; saves PNGs and returns step dicts."""
        out_dir.mkdir(parents=True, exist_ok=True)

        # Capture initial screen
        prev_screen = self.adb.screencap()
        prev_path = f"screen_{0:04d}.png"
        prev_screen.save(out_dir / prev_path)

        steps = []
        ts_ms = int(time.time() * 1000)

        for step_idx in range(seq_len):
            button = rng.choice(self.buttons)
            x, y = self.button_layout[button]
            duration = round(rng.uniform(0.08, 0.18), 3)

            self.adb.tap(x, y)
            time.sleep(self.tap_delay_s)
            ts_ms += int(self.tap_delay_s * 1000)

            next_screen = self.adb.screencap()
            next_path = f"screen_{step_idx + 1:04d}.png"
            next_screen.save(out_dir / next_path)

            steps.append({
                "sequence_id": seq_id,
                "step_id": step_idx,
                "input_screen": prev_path,
                "output_screen": next_path,
                "gesture": {
                    "type": "tap",
                    "x": x,
                    "y": y,
                    "button": button,
                    "ts_ms": ts_ms,
                    "duration": duration,
                },
            })

            prev_path = next_path

        return steps


# ---------------------------------------------------------------------------
# Main generation loop
# ---------------------------------------------------------------------------

def generate_dataset(cfg: dict[str, Any]) -> None:
    gcfg = cfg["generation"]
    rng = random.Random(gcfg["seed"])

    adb = ADBClient(gcfg["emulator_serial"])
    adb.wait_for_device()

    session = CalculatorSession(
        adb=adb,
        button_layout={k: list(v) for k, v in gcfg["button_layout"].items()},
        package=gcfg["package"],
        activity=gcfg["activity"],
        tap_delay_ms=gcfg["tap_delay_ms"],
    )

    out_root = Path(gcfg["output_dir"])
    seq_root = out_root / "sequences"
    manifest_dir = out_root / "manifests"

    all_records: list[dict[str, Any]] = []

    for seq_idx in range(gcfg["n_sequences"]):
        seq_id = f"calc_seq_{seq_idx:06d}"
        seq_dir = seq_root / seq_id
        seq_len = rng.randint(gcfg["min_seq_len"], gcfg["max_seq_len"])

        print(f"[{seq_idx + 1}/{gcfg['n_sequences']}] {seq_id}  len={seq_len}")

        session.reset()
        steps = session.record(seq_len, seq_id, seq_dir, rng)
        write_sequence_steps(seq_dir, steps)

        all_records.append({
            "sequence_id": seq_id,
            "sequence_dir": str(seq_dir.relative_to(out_root)),
            "n_steps": len(steps),
            "screen_meta": {
                "width": gcfg["screen_width"],
                "height": gcfg["screen_height"],
                "dpi": gcfg["dpi"],
            },
        })

    split_and_write_manifests(all_records, manifest_dir, seed=gcfg["seed"])
    print(f"Done. Wrote {len(all_records)} sequences to {out_root}.")


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Generate neural-runtime calculator dataset")
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()

    with open(args.config) as fh:
        cfg = yaml.safe_load(fh)

    generate_dataset(cfg)


if __name__ == "__main__":
    main()
