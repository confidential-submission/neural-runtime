"""Training script for the neural runtime calculator.

Usage:
    python train.py --config config.yaml
    python train.py --config config.yaml --resume checkpoints/epoch_10.pt
"""
from __future__ import annotations

import argparse
import math
import os
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from data import CalcStepDataset
from losses import CompositeLoss
from model import NeuralRuntime


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def save_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer,
    scheduler,
    epoch: int,
    best_val_loss: float,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "best_val_loss": best_val_loss,
        },
        path,
    )


def load_checkpoint(path: str | Path, model: nn.Module, optimizer, scheduler):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model"])
    optimizer.load_state_dict(ckpt["optimizer"])
    scheduler.load_state_dict(ckpt["scheduler"])
    return ckpt["epoch"], ckpt["best_val_loss"]


# ---------------------------------------------------------------------------
# Train / val loops
# ---------------------------------------------------------------------------

def train_one_epoch(
    model: NeuralRuntime,
    loader: DataLoader,
    criterion: CompositeLoss,
    optimizer,
    device: torch.device,
    grad_clip: float,
    writer: SummaryWriter,
    global_step: int,
    log_every: int,
) -> tuple[float, int]:
    model.train()
    total_loss = 0.0
    n_batches = 0

    for screen_t, gesture, screen_t1 in tqdm(loader, desc="  train", leave=False):
        screen_t = screen_t.to(device, non_blocking=True)
        gesture = gesture.to(device, non_blocking=True)
        screen_t1 = screen_t1.to(device, non_blocking=True)

        pred = model(screen_t, gesture)
        loss, breakdown = criterion(pred, screen_t1)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if grad_clip > 0:
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()

        total_loss += loss.item()
        n_batches += 1

        if global_step % log_every == 0:
            for k, v in breakdown.items():
                writer.add_scalar(f"train/{k}", v.item(), global_step)

        global_step += 1

    return total_loss / max(n_batches, 1), global_step


@torch.no_grad()
def validate(
    model: NeuralRuntime,
    loader: DataLoader,
    criterion: CompositeLoss,
    device: torch.device,
) -> float:
    model.eval()
    total_loss = 0.0
    n_batches = 0

    for screen_t, gesture, screen_t1 in tqdm(loader, desc="  val  ", leave=False):
        screen_t = screen_t.to(device, non_blocking=True)
        gesture = gesture.to(device, non_blocking=True)
        screen_t1 = screen_t1.to(device, non_blocking=True)

        pred = model(screen_t, gesture)
        loss, _ = criterion(pred, screen_t1)
        total_loss += loss.item()
        n_batches += 1

    return total_loss / max(n_batches, 1)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--resume", default=None, help="Path to checkpoint to resume from")
    args = parser.parse_args()

    with open(args.config) as fh:
        cfg = yaml.safe_load(fh)

    set_seed(cfg["training"]["seed"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Datasets & loaders
    dcfg = cfg["data"]
    data_root = Path(dcfg.get("data_root", "data/raw"))

    train_ds = CalcStepDataset(
        dcfg["train_manifest"], data_root,
        img_height=dcfg["img_height"], img_width=dcfg["img_width"],
        screen_width=dcfg["native_width"], screen_height=dcfg["native_height"],
    )
    val_ds = CalcStepDataset(
        dcfg["val_manifest"], data_root,
        img_height=dcfg["img_height"], img_width=dcfg["img_width"],
        screen_width=dcfg["native_width"], screen_height=dcfg["native_height"],
    )
    train_loader = DataLoader(
        train_ds, batch_size=dcfg["batch_size"], shuffle=True,
        num_workers=dcfg["num_workers"], pin_memory=dcfg["pin_memory"],
    )
    val_loader = DataLoader(
        val_ds, batch_size=dcfg["batch_size"], shuffle=False,
        num_workers=dcfg["num_workers"], pin_memory=dcfg["pin_memory"],
    )

    # Model
    mcfg = cfg["model"]
    model = NeuralRuntime(pretrained=mcfg["pretrained"], d_gest=mcfg["d_gest"]).to(device)

    # Loss
    lcfg = cfg["loss"]
    criterion = CompositeLoss(
        lambda_ssim=lcfg["lambda_ssim"],
        lambda_perceptual=lcfg["lambda_perceptual"],
        lambda_ocr=lcfg["lambda_ocr"],
        display_y0=lcfg["display_y0"],
        display_y1=lcfg["display_y1"],
    ).to(device)

    # Optimiser & scheduler
    tcfg = cfg["training"]
    optimizer = AdamW(
        model.parameters(), lr=tcfg["lr"], weight_decay=tcfg["weight_decay"]
    )
    n_epochs = tcfg["epochs"]
    warmup_epochs = tcfg["warmup_epochs"]
    warmup_sched = LinearLR(optimizer, start_factor=0.1, end_factor=1.0, total_iters=warmup_epochs)
    cosine_sched = CosineAnnealingLR(optimizer, T_max=n_epochs - warmup_epochs, eta_min=1e-6)
    scheduler = SequentialLR(optimizer, [warmup_sched, cosine_sched], milestones=[warmup_epochs])

    writer = SummaryWriter(log_dir=tcfg["log_dir"])
    ckpt_dir = Path(tcfg["checkpoint_dir"])
    log_every = tcfg["log_every_n_steps"]
    val_every = tcfg["val_every_n_epochs"]

    start_epoch = 0
    best_val_loss = float("inf")
    global_step = 0

    if args.resume:
        start_epoch, best_val_loss = load_checkpoint(args.resume, model, optimizer, scheduler)
        start_epoch += 1
        global_step = start_epoch * len(train_loader)
        print(f"Resumed from epoch {start_epoch}, best_val_loss={best_val_loss:.4f}")

    for epoch in range(start_epoch, n_epochs):
        print(f"\nEpoch {epoch + 1}/{n_epochs}  lr={optimizer.param_groups[0]['lr']:.2e}")

        train_loss, global_step = train_one_epoch(
            model, train_loader, criterion, optimizer, device,
            tcfg["grad_clip"], writer, global_step, log_every,
        )
        writer.add_scalar("train/epoch_loss", train_loss, epoch)
        print(f"  train loss: {train_loss:.4f}")

        if (epoch + 1) % val_every == 0:
            val_loss = validate(model, val_loader, criterion, device)
            writer.add_scalar("val/loss", val_loss, epoch)
            print(f"  val   loss: {val_loss:.4f}")

            ckpt_path = ckpt_dir / f"epoch_{epoch + 1:04d}.pt"
            save_checkpoint(ckpt_path, model, optimizer, scheduler, epoch, best_val_loss)

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                save_checkpoint(ckpt_dir / "best.pt", model, optimizer, scheduler, epoch, best_val_loss)
                print(f"  → new best ({best_val_loss:.4f}), saved best.pt")

        scheduler.step()

    writer.close()
    print("Training complete.")


if __name__ == "__main__":
    main()
