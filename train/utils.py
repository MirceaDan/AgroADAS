"""AgroADAS Utilities: seeding, checkpoints, headless plotting, and overlays."""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def save_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    loss: float,
    filename: str | Path,
    extra: Optional[Dict] = None,
) -> None:
    path = Path(filename)
    path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "loss": float(loss),
    }
    if extra:
        checkpoint.update(extra)
    torch.save(checkpoint, str(path))


def load_checkpoint(
    model: torch.nn.Module,
    optimizer: Optional[torch.optim.Optimizer],
    filename: str | Path,
    map_location: str = "cpu",
):
    checkpoint = torch.load(str(filename), map_location=map_location, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    if optimizer is not None and "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    return checkpoint.get("epoch", 0), checkpoint.get("loss", float("inf"))


class AverageMeter:
    def __init__(self):
        self.reset()

    def reset(self):
        self.sum = 0.0
        self.count = 0
        self.avg = 0.0

    def update(self, value: float, n: int = 1):
        self.sum += float(value) * n
        self.count += n
        self.avg = self.sum / max(self.count, 1)


CLASS_COLORS_RGB = np.array(
    [
        [0, 0, 0],        # 0: background
        [46, 204, 113],   # 1: unplowed (green)
        [160, 82, 45],    # 2: plowed (brown)
        [52, 152, 219],   # 3: path (blue)
    ],
    dtype=np.uint8,
)


def overlay_mask(
    image: np.ndarray,
    mask: np.ndarray,
    alpha: float = 0.4,
) -> np.ndarray:
    img = image.copy()
    clipped = np.clip(mask.astype(np.int64), 0, len(CLASS_COLORS_RGB) - 1)
    color_mask = CLASS_COLORS_RGB[clipped]
    # Blend only foreground classes so background remains crisp
    fg = clipped > 0
    out = img.copy()
    if np.any(fg):
        blended = cv2.addWeighted(img, 1.0 - alpha, color_mask, alpha, 0)
        out[fg] = blended[fg]
    return out


def draw_waypoints(
    image: np.ndarray,
    waypoints: np.ndarray,
    color_rgb=(255, 50, 50),
    normalized: bool = True,
    radius: int = 6,
    label_prefix: str = "",
) -> np.ndarray:
    img = image.copy()
    h, w = img.shape[:2]
    pts = np.asarray(waypoints, dtype=np.float32)
    if normalized:
        pts_px = np.stack([pts[:, 0] * (w - 1), pts[:, 1] * (h - 1)], axis=-1)
    else:
        pts_px = pts

    int_pts = [(int(round(x)), int(round(y))) for x, y in pts_px]
    for i in range(len(int_pts) - 1):
        cv2.line(img, int_pts[i], int_pts[i + 1], color_rgb, 2, cv2.LINE_AA)
    for i, (x, y) in enumerate(int_pts):
        cv2.circle(img, (x, y), radius, color_rgb, -1, cv2.LINE_AA)
        cv2.circle(img, (x, y), radius + 1, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(
            img,
            f"{label_prefix}{i}",
            (x + 6, max(12, y - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            color_rgb,
            1,
            cv2.LINE_AA,
        )
    return img


def visualize_prediction(
    image: np.ndarray,
    mask: np.ndarray,
    waypoints: np.ndarray,
    normalized: bool = True,
) -> np.ndarray:
    overlay = overlay_mask(image, mask)
    overlay = draw_waypoints(overlay, waypoints, normalized=normalized)
    return overlay


def plot_losses(
    train_history: Sequence[Dict[str, float]] | Sequence[float],
    val_history: Sequence[Dict[str, float]] | Sequence[float],
    save_path: Optional[str | Path] = None,
) -> None:
    if len(train_history) == 0:
        return

    if isinstance(train_history[0], dict):
        fig, axes = plt.subplots(1, 3, figsize=(14, 4))
        keys = [
            ("total", "Total Loss"),
            ("seg", "Segmentation Loss (Dice+CE)"),
            ("wp", "Waypoint MSE (norm)"),
        ]
        for ax, (k, title) in zip(axes, keys):
            ax.plot([e[k] for e in train_history], label="Train")
            ax.plot([e[k] for e in val_history], label="Val")
            ax.set_title(title)
            ax.set_xlabel("Epoch")
            ax.grid(True, alpha=0.3)
            ax.legend()
        plt.tight_layout()
    else:
        plt.figure(figsize=(8, 5))
        plt.plot(train_history, label="Train")
        plt.plot(val_history, label="Validation")
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()

    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(str(out), dpi=150)
    plt.close("all")


def save_prediction(image: np.ndarray, filename: str | Path) -> None:
    out = Path(filename)
    out.parent.mkdir(parents=True, exist_ok=True)
    bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(out), bgr)


def count_parameters(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def print_model_summary(model: torch.nn.Module) -> None:
    params = count_parameters(model)
    print(f"Model: {model.__class__.__name__} | Trainable parameters: {params:,}")

