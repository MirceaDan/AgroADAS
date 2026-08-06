import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from scipy.ndimage import distance_transform_edt


############################################################
# Dice Loss  —  L_Dice
############################################################

class DiceLoss(nn.Module):
    """Dice loss encouraging region overlap between predicted and ground-truth
    segmentation masks.

    L_Dice = 1 - (2 * |pred ∩ target| + ε) / (|pred| + |target| + ε)
    """

    def __init__(self, smooth=1.0):
        super().__init__()
        self.smooth = smooth

    def forward(self, pred, target):
        # pred   : [B, K, H, W]  raw logits
        # target : [B, H, W]     integer class labels
        num_classes = pred.shape[1]
        pred_soft = torch.softmax(pred, dim=1)
        target_one_hot = (
            F.one_hot(target.long(), num_classes)
            .permute(0, 3, 1, 2)
            .float()
        )
        dims = (0, 2, 3)
        intersection = (pred_soft * target_one_hot).sum(dim=dims)
        cardinality = pred_soft.sum(dim=dims) + target_one_hot.sum(dim=dims)
        dice_score = (2.0 * intersection + self.smooth) / (cardinality + self.smooth)
        return 1.0 - dice_score.mean()


############################################################
# Boundary Consistency Loss  —  L_bc
############################################################

def _boundary_consistency_loss(pred_seg, pred_wp, num_waypoints):
    """Boundary consistency constraint.

    L_bc = (1/N) * Σ_i  d(p̂_i, B)²

    where B = { (x,y) | ∇L(x,y) ≠ 0 } is the semantic boundary extracted
    from the discrete label map L = argmax S, and d(·, B) is the Euclidean
    distance to the nearest boundary point.

    Args:
        pred_seg      : [B, K, H, W]  raw segmentation logits
        pred_wp       : [B, N*2]      predicted waypoint coordinates (u, v pairs)
        num_waypoints : int           number of waypoints N

    Returns:
        Scalar loss tensor (differentiable w.r.t. pred_wp).
    """
    B_batch, K, H, W = pred_seg.shape
    N = num_waypoints
    device = pred_seg.device

    # --- Extract semantic boundary B = ∂L (no gradient needed here) ---
    with torch.no_grad():
        L = pred_seg.argmax(dim=1).float()          # [B, H, W]
        pad = F.pad(L.unsqueeze(1), (1, 1, 1, 1), mode='replicate')
        dx = pad[:, :, 1:-1, 2:] - pad[:, :, 1:-1, :-2]
        dy = pad[:, :, 2:, 1:-1] - pad[:, :, :-2, 1:-1]
        boundary = ((dx.abs() + dy.abs()) > 0).squeeze(1)  # [B, H, W] bool

    # --- Compute per-sample distance transform and sample at waypoints ---
    per_sample = []
    wp_reshaped = pred_wp.reshape(B_batch, N, 2)   # [B, N, 2]  (u=col, v=row)

    for b in range(B_batch):
        b_mask = boundary[b].cpu().numpy().astype(bool)

        if b_mask.any():
            dist_map = distance_transform_edt(~b_mask).astype(np.float32)
        else:
            dist_map = np.zeros((H, W), dtype=np.float32)

        # Distance map tensor — not part of the autograd graph
        dist_tensor = torch.from_numpy(dist_map).to(device).view(1, 1, H, W)

        # Normalise waypoint coords to [-1, 1] for grid_sample
        wp_b   = wp_reshaped[b]                              # [N, 2]
        u_norm = (wp_b[:, 0] / (W - 1)) * 2.0 - 1.0        # [N]
        v_norm = (wp_b[:, 1] / (H - 1)) * 2.0 - 1.0        # [N]

        # grid_sample: input [1,1,H,W], grid [1,1,N,2]
        grid = torch.stack([u_norm, v_norm], dim=-1).view(1, 1, N, 2)

        sampled = F.grid_sample(
            dist_tensor,
            grid,
            mode='bilinear',
            align_corners=True,
            padding_mode='border'
        ).view(N)                                            # [N]

        per_sample.append((sampled ** 2).mean())

    return torch.stack(per_sample).mean()


############################################################
# Multi-Task Loss  —  L = λ_seg·L_seg + λ_wp·L_wp + λ_bc·L_bc
############################################################

class MultiTaskLoss(nn.Module):
    """SBCWL multi-task loss.

    L_seg = L_Dice + L_BCE
    L_wp  = (1/N) Σ ||p̂_i - p_i||²
    L_bc  = (1/N) Σ d(p̂_i, B)²
    L     = λ_seg·L_seg + λ_wp·L_wp + λ_bc·L_bc
    """

    def __init__(self,
                 lambda_seg=1.0,
                 lambda_wp=1.0,
                 lambda_bc=0.1):
        super().__init__()
        self.lambda_seg = lambda_seg
        self.lambda_wp  = lambda_wp
        self.lambda_bc  = lambda_bc
        self.dice = DiceLoss()
        self.bce  = nn.CrossEntropyLoss()
        self.mse  = nn.MSELoss()

    def forward(self,
                pred_seg,
                gt_seg,
                pred_wp,
                gt_wp):
        # L_seg = L_Dice + L_BCE
        loss_seg = self.dice(pred_seg, gt_seg) + self.bce(pred_seg, gt_seg)

        # L_wp  = MSE
        loss_wp  = self.mse(pred_wp, gt_wp)

        # L_bc  = boundary consistency constraint
        num_waypoints = pred_wp.shape[1] // 2
        loss_bc  = _boundary_consistency_loss(pred_seg, pred_wp, num_waypoints)

        total = (
            self.lambda_seg * loss_seg
            + self.lambda_wp  * loss_wp
            + self.lambda_bc  * loss_bc
        )
        return total