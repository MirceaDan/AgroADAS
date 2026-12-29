"""SBCWL Multi-Task Loss Functions.

All waypoint regression and boundary-consistency terms operate in normalized
[0, 1] coordinates so L_seg, L_wp, and L_bc have compatible numerical scales.
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import distance_transform_edt

try:
    from .phi import extract_navigation_boundary
except ImportError:
    from phi import extract_navigation_boundary


class DiceLoss(nn.Module):
    """Multi-class soft Dice loss averaged over classes present in target or prediction."""

    def __init__(self, smooth: float = 1.0):
        super().__init__()
        self.smooth = smooth

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        num_classes = pred.shape[1]
        pred_soft = torch.softmax(pred, dim=1)
        target_one_hot = (
            F.one_hot(target.long(), num_classes).permute(0, 3, 1, 2).float()
        )
        dims = (0, 2, 3)
        intersection = (pred_soft * target_one_hot).sum(dim=dims)
        cardinality = pred_soft.sum(dim=dims) + target_one_hot.sum(dim=dims)
        dice_score = (2.0 * intersection + self.smooth) / (cardinality + self.smooth)
        return 1.0 - dice_score.mean()


def _boundary_consistency_loss(
    pred_seg: torch.Tensor,
    pred_wp: torch.Tensor,
    target_boundary_dist: Optional[torch.Tensor] = None,
    gt_seg: Optional[torch.Tensor] = None,
    has_boundary: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Normalized boundary consistency constraint L_bc.

    Extracts the navigation boundary B from the predicted discrete label map
    L = argmax(pred_seg) (falling back to gt_seg only when the predicted label
    map is spatially uniform and has no boundary pixels). Computes the Euclidean
    distance transform normalized by the image diagonal sqrt(H^2 + W^2), samples
    d_norm(p_hat_i, B) via bilinear grid_sample (differentiable w.r.t. pred_wp),
    and penalizes:
        - (d_norm(p_hat_i, B) - d_target_i)^2   when target_boundary_dist is provided
          (offset boundary following, e.g. tractor path inside unplowed soil);
        - d_norm(p_hat_i, B)^2                  when target_boundary_dist is None
          (exact boundary following as in the original SBCWL paper).
    """
    bsz, _, h, w = pred_seg.shape
    device = pred_seg.device

    if pred_wp.ndim == 2:
        wp_reshaped = pred_wp.view(bsz, -1, 2)
    else:
        wp_reshaped = pred_wp
    num_wp = wp_reshaped.shape[1]

    diag = math.hypot(float(h), float(w))

    with torch.no_grad():
        pred_labels = pred_seg.argmax(dim=1).cpu().numpy()
        gt_labels = gt_seg.detach().cpu().numpy() if gt_seg is not None else None

    per_sample = []
    for b in range(bsz):
        if has_boundary is not None and not bool(has_boundary[b].item()):
            per_sample.append(wp_reshaped[b].sum() * 0.0)
            continue

        b_mask = extract_navigation_boundary(pred_labels[b]) > 0
        if not b_mask.any() and gt_labels is not None:
            b_mask = extract_navigation_boundary(gt_labels[b]) > 0

        if not b_mask.any():
            per_sample.append(wp_reshaped[b].sum() * 0.0)
            continue

        dist_map = (distance_transform_edt(~b_mask).astype(np.float32)) / max(diag, 1.0)
        dist_tensor = torch.from_numpy(dist_map).to(device).view(1, 1, h, w)

        # pred_wp is normalized in [0, 1] -> map to [-1, 1] for grid_sample
        wp_b = wp_reshaped[b]
        u_grid = wp_b[:, 0] * 2.0 - 1.0
        v_grid = wp_b[:, 1] * 2.0 - 1.0
        grid = torch.stack([u_grid, v_grid], dim=-1).view(1, 1, num_wp, 2)

        sampled_dist = F.grid_sample(
            dist_tensor,
            grid,
            mode="bilinear",
            align_corners=True,
            padding_mode="border",
        ).view(num_wp)

        if target_boundary_dist is not None:
            residual = sampled_dist - target_boundary_dist[b].to(device)
        else:
            residual = sampled_dist

        per_sample.append((residual ** 2).mean())

    return torch.stack(per_sample).mean()


class MultiTaskLoss(nn.Module):
    """SBCWL multi-task loss:
        L = lambda_seg * (L_Dice + L_CE) + lambda_wp * L_wp + lambda_bc * L_bc
    """

    def __init__(
        self,
        lambda_seg: float = 1.0,
        lambda_wp: float = 5.0,
        lambda_bc: float = 0.5,
        use_offset_bc: bool = True,
    ):
        super().__init__()
        self.lambda_seg = lambda_seg
        self.lambda_wp = lambda_wp
        self.lambda_bc = lambda_bc
        self.use_offset_bc = use_offset_bc
        self.dice = DiceLoss()
        self.ce = nn.CrossEntropyLoss()

    def forward(
        self,
        pred_seg: torch.Tensor,
        gt_seg: torch.Tensor,
        pred_wp: torch.Tensor,
        gt_wp: torch.Tensor,
        target_boundary_dist: Optional[torch.Tensor] = None,
        has_boundary: Optional[torch.Tensor] = None,
        return_components: bool = False,
    ) -> torch.Tensor | Tuple[torch.Tensor, Dict[str, float]]:
        loss_dice = self.dice(pred_seg, gt_seg)
        loss_ce = self.ce(pred_seg, gt_seg)
        loss_seg = loss_dice + loss_ce

        # Align shapes [B, N, 2]
        if pred_wp.ndim == 2:
            pred_wp = pred_wp.view(pred_wp.shape[0], -1, 2)
        if gt_wp.ndim == 2:
            gt_wp = gt_wp.view(gt_wp.shape[0], -1, 2)

        # (1/N) * sum ||p_hat_i - p_i||_2^2 in normalized coordinates
        loss_wp = ((pred_wp - gt_wp) ** 2).sum(dim=-1).mean()

        bc_target = target_boundary_dist if self.use_offset_bc else None
        loss_bc = _boundary_consistency_loss(
            pred_seg,
            pred_wp,
            target_boundary_dist=bc_target,
            gt_seg=gt_seg,
            has_boundary=has_boundary,
        )

        total = (
            self.lambda_seg * loss_seg
            + self.lambda_wp * loss_wp
            + self.lambda_bc * loss_bc
        )

        if return_components:
            components = {
                "total": float(total.detach().item()),
                "seg": float(loss_seg.detach().item()),
                "dice": float(loss_dice.detach().item()),
                "ce": float(loss_ce.detach().item()),
                "wp": float(loss_wp.detach().item()),
                "bc": float(loss_bc.detach().item()),
            }
            return total, components
        return total