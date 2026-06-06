"""Utilities for reading and writing JSONL dataset manifests.

Each manifest line is a JSON object with at minimum:
  sequence_id, sequence_dir, n_steps

The global manifest indexes sequences; per-sequence steps live in
<sequence_dir>/steps.jsonl.
"""
from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any


def read_manifest(path: str | Path) -> list[dict[str, Any]]:
    records = []
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def write_manifest(path: str | Path, records: list[dict[str, Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fh:
        for rec in records:
            fh.write(json.dumps(rec) + "\n")


def read_sequence_steps(sequence_dir: str | Path) -> list[dict[str, Any]]:
    return read_manifest(Path(sequence_dir) / "steps.jsonl")


def write_sequence_steps(
    sequence_dir: str | Path, steps: list[dict[str, Any]]
) -> None:
    write_manifest(Path(sequence_dir) / "steps.jsonl", steps)


def split_and_write_manifests(
    all_records: list[dict[str, Any]],
    out_dir: str | Path,
    train_frac: float = 0.769,
    val_frac: float = 0.115,
    seed: int = 42,
) -> tuple[list, list, list]:
    """Shuffle and split into train / val / test manifests.

    Default fractions match the paper (10 000 / 1 500 / 1 500 out of 13 000).
    """
    out_dir = Path(out_dir)
    rng = random.Random(seed)
    shuffled = all_records[:]
    rng.shuffle(shuffled)

    n = len(shuffled)
    n_train = int(n * train_frac)
    n_val = int(n * val_frac)

    train = shuffled[:n_train]
    val = shuffled[n_train : n_train + n_val]
    test = shuffled[n_train + n_val :]

    write_manifest(out_dir / "train.jsonl", train)
    write_manifest(out_dir / "val.jsonl", val)
    write_manifest(out_dir / "test.jsonl", test)

    return train, val, test
