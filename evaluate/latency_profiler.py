"""On-device latency profiler (Section 4.3 of the paper).

Profiles per-step inference time across CPU, CUDA GPU, and ONNX Runtime
providers (proxy for NNAPI on desktop).  Reports median, p95, and p99
latencies matching the distributions shown in Figure 7b.
"""
from __future__ import annotations

import time
from typing import Any

import numpy as np
import torch


def _make_dummy_inputs(
    batch: int,
    img_height: int,
    img_width: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    screen = torch.randn(batch, 3, img_height, img_width, device=device)
    gesture = torch.rand(batch, 6, device=device)
    return screen, gesture


def _percentile(arr: list[float], p: float) -> float:
    return float(np.percentile(arr, p))


def profile_pytorch(
    model: torch.nn.Module,
    device: torch.device,
    img_height: int = 540,
    img_width: int = 960,
    n_warmup: int = 20,
    n_eval: int = 200,
    batch: int = 1,
) -> dict[str, Any]:
    """Time forward passes on a PyTorch model.

    Returns latency stats in milliseconds.
    """
    model = model.to(device).eval()
    screen, gesture = _make_dummy_inputs(batch, img_height, img_width, device)
    is_cuda = device.type == "cuda"

    with torch.no_grad():
        # Warmup
        for _ in range(n_warmup):
            _ = model(screen, gesture)
        if is_cuda:
            torch.cuda.synchronize(device)

        # Timed runs
        latencies_ms: list[float] = []
        for _ in range(n_eval):
            if is_cuda:
                torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            _ = model(screen, gesture)
            if is_cuda:
                torch.cuda.synchronize(device)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    return _summarise(latencies_ms, label=device.type.upper())


def profile_onnx(
    onnx_path: str,
    providers: list[str] | None = None,
    img_height: int = 540,
    img_width: int = 960,
    n_warmup: int = 20,
    n_eval: int = 200,
    batch: int = 1,
) -> dict[str, Any]:
    """Time ONNX Runtime inference (CPU / CUDA / TensorRT providers).

    Requires `onnxruntime` (or `onnxruntime-gpu`) to be installed.
    """
    import onnxruntime as ort  # optional dependency

    providers = providers or ["CPUExecutionProvider"]
    sess = ort.InferenceSession(onnx_path, providers=providers)

    screen_np = np.random.randn(batch, 3, img_height, img_width).astype(np.float32)
    gesture_np = np.random.rand(batch, 6).astype(np.float32)
    feeds = {
        sess.get_inputs()[0].name: screen_np,
        sess.get_inputs()[1].name: gesture_np,
    }

    for _ in range(n_warmup):
        sess.run(None, feeds)

    latencies_ms: list[float] = []
    for _ in range(n_eval):
        t0 = time.perf_counter()
        sess.run(None, feeds)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    label = "+".join(p.replace("ExecutionProvider", "") for p in providers)
    return _summarise(latencies_ms, label=label)


def _summarise(latencies_ms: list[float], label: str) -> dict[str, Any]:
    return {
        "backend": label,
        "n_runs": len(latencies_ms),
        "p50_ms": _percentile(latencies_ms, 50),
        "p95_ms": _percentile(latencies_ms, 95),
        "p99_ms": _percentile(latencies_ms, 99),
        "mean_ms": float(np.mean(latencies_ms)),
        "min_ms": float(np.min(latencies_ms)),
        "max_ms": float(np.max(latencies_ms)),
    }


def profile_all_backends(
    model: torch.nn.Module,
    onnx_path: str | None = None,
    img_height: int = 540,
    img_width: int = 960,
    n_warmup: int = 20,
    n_eval: int = 200,
) -> list[dict[str, Any]]:
    """Profile CPU, GPU (if available), and ONNX (if path provided)."""
    results = []

    results.append(profile_pytorch(model, torch.device("cpu"),
                                   img_height, img_width, n_warmup, n_eval))

    if torch.cuda.is_available():
        results.append(profile_pytorch(model, torch.device("cuda"),
                                       img_height, img_width, n_warmup, n_eval))

    if onnx_path:
        results.append(profile_onnx(onnx_path, ["CPUExecutionProvider"],
                                    img_height, img_width, n_warmup, n_eval))
        try:
            results.append(profile_onnx(onnx_path, ["CUDAExecutionProvider", "CPUExecutionProvider"],
                                        img_height, img_width, n_warmup, n_eval))
        except Exception:
            pass  # CUDA provider not available in this ort build

    return results
