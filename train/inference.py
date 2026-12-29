"""Inference and qualitative overlay rendering for AgroADAS SBCWL models."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple

import cv2
import numpy as np
import torch

try:
    from . import config
    from .model import AgriBoundaryNet
    from .phi import extract_navigation_boundary
    from .utils import draw_waypoints, overlay_mask, save_prediction
except ImportError:
    import config
    from model import AgriBoundaryNet
    from phi import extract_navigation_boundary
    from utils import draw_waypoints, overlay_mask, save_prediction

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def load_model_from_checkpoint(
    checkpoint_path: str | Path,
    device: torch.device,
    num_classes: int = config.NUM_CLASSES,
    num_waypoints: int = config.NUM_WAYPOINTS,
) -> AgriBoundaryNet:
    ckpt = torch.load(str(checkpoint_path), map_location=device, weights_only=False)
    model = AgriBoundaryNet(
        num_classes=ckpt.get("num_classes", num_classes),
        num_waypoints=ckpt.get("num_waypoints", num_waypoints),
        pretrained=False,
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()
    return model


@torch.no_grad()
def predict_rgb(
    model: AgriBoundaryNet,
    image_rgb: np.ndarray,
    device: torch.device,
    width: int = config.IMAGE_WIDTH,
    height: int = config.IMAGE_HEIGHT,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run inference on an RGB uint8 image.

    Returns:
        resized_rgb: [H, W, 3] uint8
        pred_mask:   [H, W] uint8 class IDs
        pred_wp:     [N, 2] float32 normalized (u, v) in [0, 1]
    """
    resized = cv2.resize(image_rgb, (width, height), interpolation=cv2.INTER_LINEAR)
    norm = (resized.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    tensor = torch.from_numpy(norm.transpose(2, 0, 1)).unsqueeze(0).to(device)

    seg_logits, wp_norm = model(tensor)
    pred_mask = torch.argmax(seg_logits, dim=1)[0].cpu().numpy().astype(np.uint8)
    pred_wp = wp_norm[0].cpu().numpy().astype(np.float32)
    return resized, pred_mask, pred_wp


def render_comparison_overlay(
    image_rgb: np.ndarray,
    pred_mask: np.ndarray,
    pred_wp_norm: np.ndarray,
    gt_mask: Optional[np.ndarray] = None,
    gt_wp_norm: Optional[np.ndarray] = None,
    title: Optional[str] = None,
) -> np.ndarray:
    """Render side-by-side GT vs Predicted overlay with boundary and waypoints."""
    h, w = image_rgb.shape[:2]

    # Right panel: Predicted mask + predicted navigation boundary (yellow) + GT (green) + Pred (red)
    pred_vis = overlay_mask(image_rgb, pred_mask, alpha=0.35)
    pred_b = extract_navigation_boundary(pred_mask)
    pred_vis[pred_b > 0] = (255, 255, 0)
    if gt_wp_norm is not None:
        pred_vis = draw_waypoints(pred_vis, gt_wp_norm, color_rgb=(0, 255, 0), normalized=True, label_prefix="G")
    pred_vis = draw_waypoints(pred_vis, pred_wp_norm, color_rgb=(255, 50, 50), normalized=True, label_prefix="P")
    cv2.putText(pred_vis, "PRED (red=P, green=G, yellow=B_pred)", (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(pred_vis, "PRED (red=P, green=G, yellow=B_pred)", (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 0, 0), 1, cv2.LINE_AA)

    if gt_mask is None:
        return pred_vis

    gt_vis = overlay_mask(image_rgb, gt_mask, alpha=0.35)
    gt_b = extract_navigation_boundary(gt_mask)
    gt_vis[gt_b > 0] = (255, 255, 0)
    if gt_wp_norm is not None:
        gt_vis = draw_waypoints(gt_vis, gt_wp_norm, color_rgb=(0, 255, 0), normalized=True, label_prefix="G")
    header = f"GT ({title})" if title else "GT (green=G, yellow=B_gt)"
    cv2.putText(gt_vis, header, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(gt_vis, header, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 0, 0), 1, cv2.LINE_AA)

    return np.concatenate([gt_vis, pred_vis], axis=1)


def save_comparison_overlay(
    out_path: str | Path,
    image_rgb: np.ndarray,
    pred_mask: np.ndarray,
    pred_wp_norm: np.ndarray,
    gt_mask: Optional[np.ndarray] = None,
    gt_wp_norm: Optional[np.ndarray] = None,
    title: Optional[str] = None,
) -> None:
    canvas = render_comparison_overlay(
        image_rgb=image_rgb,
        pred_mask=pred_mask,
        pred_wp_norm=pred_wp_norm,
        gt_mask=gt_mask,
        gt_wp_norm=gt_wp_norm,
        title=title,
    )
    save_prediction(canvas, out_path)