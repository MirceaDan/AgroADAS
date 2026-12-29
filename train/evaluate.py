"""AgroADAS SBCWL Evaluation Metrics and Validation Loop."""

from __future__ import annotations

from typing import Dict

import numpy as np
import torch

try:
    from . import config
    from .dataset import compute_waypoint_boundary_distances
except ImportError:
    import config
    from dataset import compute_waypoint_boundary_distances


def compute_iou(pred_mask, gt_mask, num_classes: int = config.NUM_CLASSES) -> float:
    pred_np = pred_mask.cpu().numpy() if isinstance(pred_mask, torch.Tensor) else np.asarray(pred_mask)
    gt_np = gt_mask.cpu().numpy() if isinstance(gt_mask, torch.Tensor) else np.asarray(gt_mask)

    ious = []
    for cls in range(num_classes):
        pred = pred_np == cls
        gt = gt_np == cls
        union = np.logical_or(pred, gt).sum()
        if union == 0:
            continue
        intersection = np.logical_and(pred, gt).sum()
        ious.append(float(intersection / union))
    return float(np.mean(ious)) if ious else 0.0


def compute_dice(pred_mask, gt_mask, num_classes: int = config.NUM_CLASSES) -> float:
    pred_np = pred_mask.cpu().numpy() if isinstance(pred_mask, torch.Tensor) else np.asarray(pred_mask)
    gt_np = gt_mask.cpu().numpy() if isinstance(gt_mask, torch.Tensor) else np.asarray(gt_mask)

    dices = []
    for cls in range(num_classes):
        pred = pred_np == cls
        gt = gt_np == cls
        denom = pred.sum() + gt.sum()
        if denom == 0:
            continue
        intersection = np.logical_and(pred, gt).sum()
        dices.append(float((2.0 * intersection) / denom))
    return float(np.mean(dices)) if dices else 0.0


def compute_waypoint_metrics(
    pred_wp_norm: np.ndarray,
    gt_wp_norm: np.ndarray,
    width: int,
    height: int,
) -> Dict[str, float]:
    """Compute geometric waypoint metrics in both normalized [0, 1] and pixel units."""
    pred = np.asarray(pred_wp_norm, dtype=np.float32).reshape(-1, 2)
    gt = np.asarray(gt_wp_norm, dtype=np.float32).reshape(-1, 2)

    diff_norm = pred - gt
    euclid_norm = np.linalg.norm(diff_norm, axis=-1)
    ade_norm = float(np.mean(euclid_norm))
    fde_norm = float(euclid_norm[-1])
    rmse_norm = float(np.sqrt(np.mean(diff_norm ** 2)))
    lateral_mae_norm = float(np.mean(np.abs(diff_norm[:, 0])))

    scale = np.array([float(width), float(height)], dtype=np.float32)
    diff_px = diff_norm * scale
    euclid_px = np.linalg.norm(diff_px, axis=-1)
    ade_px = float(np.mean(euclid_px))
    fde_px = float(euclid_px[-1])
    rmse_px = float(np.sqrt(np.mean(diff_px ** 2)))
    lateral_mae_px = float(np.mean(np.abs(diff_px[:, 0])))

    # Bottom-to-top ordering check: v should decrease as waypoint index increases
    v_coords = pred[:, 1]
    monotonic = float(all(v_coords[i] >= v_coords[i + 1] - 1e-3 for i in range(len(v_coords) - 1)))

    return {
        "ade_norm": ade_norm,
        "fde_norm": fde_norm,
        "rmse_norm": rmse_norm,
        "lateral_mae_norm": lateral_mae_norm,
        "ade_px": ade_px,
        "fde_px": fde_px,
        "rmse_px": rmse_px,
        "lateral_mae_px": lateral_mae_px,
        "order_monotonic": monotonic,
    }


def evaluate(
    model: torch.nn.Module,
    dataloader,
    criterion,
    device: torch.device,
    num_classes: int = config.NUM_CLASSES,
) -> Dict[str, float]:
    model.eval()

    loss_sums = {"total": 0.0, "seg": 0.0, "dice": 0.0, "ce": 0.0, "wp": 0.0, "bc": 0.0}
    num_batches = 0

    running_iou = 0.0
    running_dice = 0.0
    wp_sums = {
        "ade_norm": 0.0,
        "fde_norm": 0.0,
        "rmse_norm": 0.0,
        "lateral_mae_norm": 0.0,
        "ade_px": 0.0,
        "fde_px": 0.0,
        "rmse_px": 0.0,
        "lateral_mae_px": 0.0,
        "order_monotonic": 0.0,
    }
    boundary_offset_errs = []
    pred_boundary_dists = []

    cls_inter = np.zeros(num_classes, dtype=np.float64)
    cls_union = np.zeros(num_classes, dtype=np.float64)
    total = 0

    with torch.no_grad():
        for sample in dataloader:
            images = sample["image"].to(device)
            masks = sample["mask"].to(device)
            waypoints = sample["waypoints"].to(device)
            target_bdist = sample.get("target_boundary_dist")
            has_boundary = sample.get("has_boundary")
            if target_bdist is not None:
                target_bdist = target_bdist.to(device)
            if has_boundary is not None:
                has_boundary = has_boundary.to(device)

            pred_seg, pred_wp = model(images)
            _, comps = criterion(
                pred_seg,
                masks,
                pred_wp,
                waypoints,
                target_boundary_dist=target_bdist,
                has_boundary=has_boundary,
                return_components=True,
            )
            for k in loss_sums:
                loss_sums[k] += comps[k]
            num_batches += 1

            pred_classes = torch.argmax(pred_seg, dim=1)
            bsz, h, w = masks.shape
            total += bsz

            for i in range(bsz):
                p_mask = pred_classes[i].cpu().numpy()
                g_mask = masks[i].cpu().numpy()
                running_iou += compute_iou(p_mask, g_mask, num_classes=num_classes)
                running_dice += compute_dice(p_mask, g_mask, num_classes=num_classes)

                for c in range(num_classes):
                    p_c = p_mask == c
                    g_c = g_mask == c
                    cls_inter[c] += np.logical_and(p_c, g_c).sum()
                    cls_union[c] += np.logical_or(p_c, g_c).sum()

                p_wp = pred_wp[i].cpu().numpy()
                g_wp = waypoints[i].cpu().numpy()
                wm = compute_waypoint_metrics(p_wp, g_wp, width=w, height=h)
                for k in wp_sums:
                    wp_sums[k] += wm[k]

                p_bdist, p_has = compute_waypoint_boundary_distances(g_mask, p_wp)
                g_bdist, g_has = compute_waypoint_boundary_distances(g_mask, g_wp)
                if p_has and g_has:
                    boundary_offset_errs.append(float(np.mean(np.abs(p_bdist - g_bdist))))
                    pred_boundary_dists.append(float(np.mean(p_bdist)))

    denom_b = max(num_batches, 1)
    denom_s = max(total, 1)

    metrics: Dict[str, float] = {
        "loss": loss_sums["total"] / denom_b,
        "total": loss_sums["total"] / denom_b,
        "seg": loss_sums["seg"] / denom_b,
        "dice": loss_sums["dice"] / denom_b,
        "ce": loss_sums["ce"] / denom_b,
        "wp": loss_sums["wp"] / denom_b,
        "bc": loss_sums["bc"] / denom_b,
        "iou": running_iou / denom_s,
        "seg_dice": running_dice / denom_s,
        "boundary_offset_mae_norm": float(np.mean(boundary_offset_errs)) if boundary_offset_errs else 0.0,
        "pred_to_gt_boundary_mean_norm": float(np.mean(pred_boundary_dists)) if pred_boundary_dists else 0.0,
    }
    for k in wp_sums:
        metrics[k] = wp_sums[k] / denom_s

    for c in range(num_classes):
        cls_name = config.CLASS_NAMES[c] if c < len(config.CLASS_NAMES) else f"class_{c}"
        metrics[f"iou_{cls_name}"] = float(cls_inter[c] / cls_union[c]) if cls_union[c] > 0 else 0.0

    return metrics