# Neural Runtime Calculator

Code release for the CIKM '26 paper:

> **From Code to Models: Demonstrating the Neural Runtime Concept Through a Mobile Calculator**  
> Anonymous Author(s). *The 35th ACM International Conference on Information and Knowledge Management*, Rome, Italy, November 2026.

---

## Overview

A **neural runtime** is an application framework in which a neural network takes the current screen image and a user gesture as input and predicts the next screen — replacing traditional symbolic control logic entirely.

This repository demonstrates the concept on the AOSP Calculator: a model trained end-to-end on `(screen_t, gesture_t, screen_{t+1})` triplets reproduces calculator behaviour purely through learned screen-to-screen transitions. No calculator logic exists in the deployed application; all behaviour emerges from the trained model.

```
screen_t ──► ScreenEncoder (ResNet-18) ──► multi-scale features
                                                    │
gesture_t ──► GestureEncoder (MLP) ──► z ──► FiLM conditioning
                                                    │
                              UNetDecoder (residual) ──► screen_t + Δ ──► ŝ_{t+1}
```

**Key results (single training run):**

| Metric | Value |
|---|---|
| Per-step OCR semantic accuracy | > 95 % |
| Median NNAPI latency (mid-tier Android) | 33 ms |
| p95 NNAPI latency | 50 ms |
| Trajectory accuracy (length ≤ 5) | ~90 % |

Trajectory accuracy degrades with sequence length as a direct consequence of the per-step, stateless architecture (Section 5 of the paper).

---

## Repository Structure

```
neural-runtime/
├── config.yaml              # All hyperparameters
├── requirements.txt
│
├── data/
│   ├── generate.py          # ADB-driven emulator data collection
│   ├── dataset.py           # CalcStepDataset / CalcSequenceDataset
│   └── manifest.py          # JSONL manifest I/O and splitting
│
├── model/
│   ├── encoder.py           # ScreenEncoder (ResNet-18) + GestureEncoder (MLP)
│   ├── film.py              # FiLMLayer: γ(z) ⊙ h + β(z)
│   ├── decoder.py           # UNetDecoder with skip connections
│   └── neural_runtime.py   # NeuralRuntime — full per-step model
│
├── losses/
│   └── composite.py         # L1 + SSIM + VGG perceptual + display-region loss
│
├── evaluate/
│   ├── ocr_checker.py       # Tesseract OCR semantic accuracy (Eq. 3)
│   ├── replay_harness.py    # Trajectory replay harness (Eq. 4)
│   └── latency_profiler.py  # CPU / GPU / ONNX-RT latency profiler
│
├── train.py                 # Training script
├── evaluate.py              # Evaluation script (all three evaluators)
└── export.py                # Export checkpoint → ONNX
```

---

## Setup

**Python 3.10+** and PyTorch 2.1+ are required.

```bash
pip install -r requirements.txt
```

Tesseract must be installed separately for OCR evaluation:

```bash
# Ubuntu / Debian
sudo apt-get install tesseract-ocr

# macOS
brew install tesseract
```

---

## Reproducing the Pipeline

### 1. Generate the Dataset

Data collection requires an Android emulator with the AOSP Calculator installed. Start Android Studio with an emulator (Pixel 6, API 33, 1080×1920 @ 420 DPI) and verify ADB connectivity:

```bash
adb devices
```

Update `generation.emulator_serial` in `config.yaml` if needed, then verify the button coordinates match your emulator layout before running at scale.

```bash
python -m data.generate --config config.yaml
```

This produces the directory structure below and writes `train.jsonl`, `val.jsonl`, and `test.jsonl` manifests:

```
data/raw/
├── sequences/
│   ├── calc_seq_000000/
│   │   ├── screen_0000.png
│   │   ├── screen_0001.png
│   │   └── steps.jsonl
│   └── ...
└── manifests/
    ├── train.jsonl   # 10 000 sequences
    ├── val.jsonl     #  1 500 sequences
    └── test.jsonl    #  1 500 sequences
```

**Dataset statistics** (matching the paper):

| Split | Sequences | Avg. length | Total steps | Size |
|---|---|---|---|---|
| Train | 10 000 | 12.4 | 124 000 | ~45 GB |
| Val   |  1 500 | 12.2 |  18 300 | ~7 GB |
| Test  |  1 500 | 12.3 |  18 450 | ~7 GB |

### 2. Train

```bash
python train.py --config config.yaml
```

To resume from a checkpoint:

```bash
python train.py --config config.yaml --resume checkpoints/epoch_0020.pt
```

Training logs are written to `logs/` (TensorBoard):

```bash
tensorboard --logdir logs/
```

Default hyperparameters (from `config.yaml`):

| Parameter | Value |
|---|---|
| Backbone | ResNet-18 (ImageNet pretrained) |
| Gesture embedding dim | 256 |
| Training resolution | 540 × 960 |
| Batch size | 16 |
| Optimiser | AdamW, lr=1e-4 |
| Scheduler | Linear warmup (5 ep) → cosine |
| Epochs | 50 |
| λ₁ (SSIM) | 0.1 |
| λ₂ (perceptual) | 0.01 |
| λ₃ (OCR proxy) | 0.05 |
| Model parameters | ~14.7 M |

### 3. Evaluate

```bash
python evaluate.py --config config.yaml --checkpoint checkpoints/best.pt
```

With ONNX latency profiling:

```bash
python evaluate.py --config config.yaml \
                   --checkpoint checkpoints/best.pt \
                   --onnx exported/neural_runtime.onnx
```

This runs all three evaluators defined in Section 4.3 of the paper and writes `eval_results.json`.

**OCR checker** — step-level semantic accuracy (Equation 3):

```
AccuracyOCR = # predictions whose OCR text matches ground truth
              ─────────────────────────────────────────────────
                              # total predictions
```

**Replay harness** — trajectory-level accuracy (Equation 4):

```
TrajectoryAcc = # trajectories where every step matches OCR
                ────────────────────────────────────────────
                             # total trajectories
```

A trajectory is matched only when *every* step in the sequence satisfies the OCR criterion. This exposes the compounding-error effect: trajectory accuracy drops sharply for sequences longer than five steps even when per-step accuracy exceeds 95%.

**Latency profiler** — reports p50, p95, p99 per-step inference time across CPU, CUDA GPU, and ONNX Runtime (a proxy for NNAPI on desktop). Target: median < 50 ms.

### 4. Export to ONNX

```bash
python export.py --config config.yaml --checkpoint checkpoints/best.pt
```

The exported model is written to `exported/neural_runtime.onnx`. Further conversion to TensorFlow Lite with post-training INT8 quantisation (for on-device NNAPI execution) is done with `tf.lite.TFLiteConverter` from the ONNX graph.

---

## Model Architecture

The model is purely per-step: each forward pass maps `(screen_t, gesture_t) → ŝ_{t+1}` with no hidden state carried between steps. This keeps per-step inference cost constant and latency predictable at the cost of trajectory robustness over long horizons.

### Screen Encoder

A ResNet-18 backbone with ImageNet-pretrained weights. Input images are in `[-1, 1]`; the encoder applies ImageNet normalisation internally. The backbone produces four feature maps used as U-Net skip connections:

| Feature | Channels | Resolution |
|---|---|---|
| c1 (layer1) | 64  | H/4  × W/4  |
| c2 (layer2) | 128 | H/8  × W/8  |
| c3 (layer3) | 256 | H/16 × W/16 |
| c4 (layer4) | 512 | H/32 × W/32 |

### Gesture Encoder

An MLP over a 6-dimensional descriptor:

```
[type_oh₀, type_oh₁, type_oh₂, x_norm, y_norm, dur_norm]
```

where `type_oh` is a one-hot over {tap, swipe, long_press} and coordinates are normalised to `[0, 1]`.

### FiLM Conditioning

The gesture embedding `z` conditions the bottleneck feature map `c4` via feature-wise linear modulation (Perez et al., 2018):

```
c̃4 = γ(z) ⊙ c4 + β(z)
```

`γ` and `β` are learned linear projections, identity-initialised (`γ ≈ 1`, `β ≈ 0`) so the model starts close to a plain visual encoder.

### Residual U-Net Decoder

Upsamples from the conditioned bottleneck back to the input resolution using skip connections. The final layer outputs a 3-channel residual `Δ` (tanh-activated), added to the input screen:

```
ŝ_{t+1} = clamp(s_t + Δ, −1, 1)
```

Skip connections at H/16, H/8, and H/4. No encoder skip exists at H/2 (ResNet-18 has no stride-1 intermediate at that scale), so the last two blocks upsample without skips.

### Training Loss

```
L = ‖ŝ - s‖₁  +  λ₁ · L_SSIM  +  λ₂ · ‖φ(ŝ) − φ(s)‖²  +  λ₃ · L_display
```

where `φ(·)` are relu3_3 features of a frozen VGG-16, and `L_display` is an L1 loss restricted to the calculator display region (a differentiable proxy for the OCR-aware loss described in the paper; set `λ₃=0` to disable).

---

## Gesture Input Format

Gestures are stored in JSON per dataset entry:

```json
{
  "gesture": {
    "type": "tap",
    "x": 390,
    "y": 1400,
    "button": "5",
    "ts_ms": 1712230456123,
    "duration": 0.12
  }
}
```

At runtime the gesture is encoded as a `(6,)` float tensor before being passed to `NeuralRuntime`. A convenience function is available:

```python
from data.dataset import _encode_gesture
g = _encode_gesture(step, screen_width=1080, screen_height=1920)  # → (6,) tensor
```

---

## Limitations

The paper frames this as a controlled feasibility study. Key limitations:

- **Application scope.** The calculator's state is fully encoded in its display. Real applications have non-visual state (databases, network buffers, scroll position) that a purely pixel-level model cannot represent.
- **Per-step architecture.** No hidden state means the model cannot recover from a misprediction; trajectory accuracy degrades monotonically with sequence length.
- **Evaluation instrument.** Tesseract is the sole OCR engine; a misread digit counts as a failure regardless of visual quality. The reported numbers include an unquantified measurement-error floor.
- **Single training run.** Multi-seed variance is not reported.
- **Energy.** Per-step latency is measured; per-step energy consumption is not. A full U-Net forward pass for integer addition is energetically disproportionate compared to the native app.

See Section 7 of the paper for the full discussion.

---

## Citation

```bibtex
@inproceedings{anon2026neuralruntime,
  title     = {From Code to Models: Demonstrating the Neural Runtime Concept Through a Mobile Calculator},
  author    = {Anonymous Author(s)},
  booktitle = {Proceedings of the 35th ACM International Conference on Information and Knowledge Management (CIKM '26)},
  year      = {2026},
  address   = {Rome, Italy},
}
```
