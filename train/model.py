"""AgroADAS SBCWL Multi-Task Network.

Architecture:
- SharedBackbone: ResNet-18 encoder returning multi-scale features (strides 4, 8, 16, 32).
- BoundaryHead (Segmentation Decoder): FPN/UNet-style decoder upsampling to exact input (H, W).
- WaypointHead: Spatial-preserving CoordConv regressor conditioned on both shared
  visual features and soft semantic/boundary probabilities, predicting N ordered
  normalized waypoints in [0, 1]^2.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models


class SharedBackbone(nn.Module):
    def __init__(self, pretrained: bool = True):
        super().__init__()
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        try:
            backbone = models.resnet18(weights=weights)
        except Exception:
            backbone = models.resnet18(weights=None)

        self.stem = nn.Sequential(
            backbone.conv1,
            backbone.bn1,
            backbone.relu,
            backbone.maxpool,
        )
        self.layer1 = backbone.layer1  # 64,  stride 4
        self.layer2 = backbone.layer2  # 128, stride 8
        self.layer3 = backbone.layer3  # 256, stride 16
        self.layer4 = backbone.layer4  # 512, stride 32

    def forward(self, x: torch.Tensor):
        s = self.stem(x)
        c2 = self.layer1(s)
        c3 = self.layer2(c2)
        c4 = self.layer3(c3)
        c5 = self.layer4(c4)
        return c2, c3, c4, c5


class _ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class BoundaryHead(nn.Module):
    """Multi-scale segmentation decoder upsampling to exact input resolution (H, W)."""

    def __init__(self, num_classes: int = 4):
        super().__init__()
        self.up4 = _ConvBlock(512 + 256, 256)
        self.up3 = _ConvBlock(256 + 128, 128)
        self.up2 = _ConvBlock(128 + 64, 64)
        self.head = nn.Sequential(
            _ConvBlock(64, 32),
            nn.Conv2d(32, num_classes, kernel_size=1),
        )

    def forward(self, features, out_size):
        c2, c3, c4, c5 = features
        x = F.interpolate(c5, size=c4.shape[2:], mode="bilinear", align_corners=False)
        x = self.up4(torch.cat([x, c4], dim=1))

        x = F.interpolate(x, size=c3.shape[2:], mode="bilinear", align_corners=False)
        x = self.up3(torch.cat([x, c3], dim=1))

        x = F.interpolate(x, size=c2.shape[2:], mode="bilinear", align_corners=False)
        x = self.up2(torch.cat([x, c2], dim=1))

        logits = self.head(x)
        return F.interpolate(logits, size=out_size, mode="bilinear", align_corners=False)


def _soft_boundary_prob(seg_probs: torch.Tensor) -> torch.Tensor:
    """Differentiable soft semantic boundary magnitude from class probabilities [B, K, H, W]."""
    pad = F.pad(seg_probs, (1, 1, 1, 1), mode="replicate")
    dx = (pad[:, :, 1:-1, 2:] - pad[:, :, 1:-1, :-2]).abs().sum(dim=1, keepdim=True)
    dy = (pad[:, :, 2:, 1:-1] - pad[:, :, :-2, 1:-1]).abs().sum(dim=1, keepdim=True)
    return torch.clamp(0.5 * (dx + dy), 0.0, 1.0)


class WaypointHead(nn.Module):
    """Spatial-preserving waypoint regressor conditioned on shared features,
    2D normalized coordinates (CoordConv), and predicted semantic/boundary probabilities.
    """

    def __init__(
        self,
        in_channels: int = 512,
        num_classes: int = 4,
        num_waypoints: int = 5,
        grid_h: int = 4,
        grid_w: int = 6,
    ):
        super().__init__()
        self.num_waypoints = num_waypoints
        self.grid_h = grid_h
        self.grid_w = grid_w

        # Inputs: shared c5 (in_channels) + seg probs (num_classes) + soft boundary (1) + coords (2)
        fused_in = in_channels + num_classes + 1 + 2
        self.spatial_conv = nn.Sequential(
            nn.Conv2d(fused_in, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((grid_h, grid_w)),
        )
        self.regressor = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * grid_h * grid_w, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.1),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, num_waypoints * 2),
            nn.Sigmoid(),
        )

    def forward(self, c5: torch.Tensor, seg_logits: torch.Tensor) -> torch.Tensor:
        bsz, _, fh, fw = c5.shape
        device, dtype = c5.device, c5.dtype

        seg_probs = torch.softmax(seg_logits, dim=1)
        soft_b = _soft_boundary_prob(seg_probs)
        sem_cue = torch.cat([seg_probs, soft_b], dim=1)
        sem_cue_ds = F.interpolate(sem_cue, size=(fh, fw), mode="bilinear", align_corners=False)

        ys = torch.linspace(0.0, 1.0, fh, device=device, dtype=dtype)
        xs = torch.linspace(0.0, 1.0, fw, device=device, dtype=dtype)
        yy, xx = torch.meshgrid(ys, xs, indexing="ij")
        coords = torch.stack([xx, yy], dim=0).unsqueeze(0).expand(bsz, -1, -1, -1)

        fused = torch.cat([c5, sem_cue_ds, coords], dim=1)
        spatial = self.spatial_conv(fused)
        out = self.regressor(spatial)
        return out.view(bsz, self.num_waypoints, 2)


class AgriBoundaryNet(nn.Module):
    def __init__(
        self,
        num_classes: int = 4,
        num_waypoints: int = 5,
        pretrained: bool = True,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.num_waypoints = num_waypoints
        self.backbone = SharedBackbone(pretrained=pretrained)
        self.segmentation = BoundaryHead(num_classes=num_classes)
        self.waypoints = WaypointHead(
            in_channels=512,
            num_classes=num_classes,
            num_waypoints=num_waypoints,
        )

    def forward(self, x: torch.Tensor):
        out_size = x.shape[2:]
        feats = self.backbone(x)
        seg = self.segmentation(feats, out_size=out_size)
        wp = self.waypoints(feats[-1], seg)
        return seg, wp


# Backwards-compatible alias referenced by train.py
AgroADAS = AgriBoundaryNet