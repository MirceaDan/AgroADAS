"""Unified world-map representation shared with C++ core and Android app."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import numpy as np

from mapping.scale_estimator import ScaleMode


@dataclass
class Pose2DWithUncertainty:
    x: float = 0.0
    y: float = 0.0
    yaw: float = 0.0
    sigma_x: float = 0.5
    sigma_y: float = 0.5
    sigma_yaw: float = 0.2
    scale_mode: ScaleMode = ScaleMode.UNKNOWN
    scale_uncertainty: float = 1.0


@dataclass
class WorldMap:
    pose: Pose2DWithUncertainty = field(default_factory=Pose2DWithUncertainty)
    landmarks_3d: List[Tuple[float, float, float]] = field(default_factory=list)
    obstacles_2d: List[Tuple[float, float, float]] = field(default_factory=list)
    boundaries: List[List[Tuple[float, float]]] = field(default_factory=list)
    max_landmarks: int = 2000

    def integrate_motion(
        self,
        delta_x: float,
        delta_y: float,
        delta_yaw: float,
        scale_mode: ScaleMode,
        scale_uncertainty: float,
        step_uncertainty: float,
    ) -> None:
        c = math.cos(self.pose.yaw)
        s = math.sin(self.pose.yaw)
        self.pose.x += delta_x * c - delta_y * s
        self.pose.y += delta_x * s + delta_y * c
        self.pose.yaw = (self.pose.yaw + delta_yaw + math.pi) % (2.0 * math.pi) - math.pi
        self.pose.scale_mode = scale_mode
        self.pose.scale_uncertainty = scale_uncertainty
        # Uncertainty grows with motion unless bounded by loop closure / metric anchor
        self.pose.sigma_x = min(5.0, math.hypot(self.pose.sigma_x, 0.05 + 0.1 * step_uncertainty))
        self.pose.sigma_y = min(5.0, math.hypot(self.pose.sigma_y, 0.05 + 0.1 * step_uncertainty))
        self.pose.sigma_yaw = min(1.5, math.hypot(self.pose.sigma_yaw, 0.02 + 0.05 * step_uncertainty))

    def add_sparse_landmarks(self, pts_cam: np.ndarray, scale: float = 1.0) -> None:
        if pts_cam.size == 0:
            return
        c = math.cos(self.pose.yaw)
        s = math.sin(self.pose.yaw)
        for pt in pts_cam[:100]:
            # Camera frame (X right, Y down, Z forward) -> Robot frame (X forward, Y left, Z up)
            rx = float(pt[2]) * scale
            ry = float(-pt[0]) * scale
            rz = float(-pt[1]) * scale
            wx = self.pose.x + rx * c - ry * s
            wy = self.pose.y + rx * s + ry * c
            self.landmarks_3d.append((wx, wy, rz))
        if len(self.landmarks_3d) > self.max_landmarks:
            self.landmarks_3d = self.landmarks_3d[-self.max_landmarks :]

    def to_protocol_dict(self) -> Dict:
        return {
            "protocol_version": "1.0",
            "pose": {
                "x": round(self.pose.x, 4),
                "y": round(self.pose.y, 4),
                "yaw": round(self.pose.yaw, 4),
                "sigma_x": round(self.pose.sigma_x, 4),
                "sigma_y": round(self.pose.sigma_y, 4),
                "sigma_yaw": round(self.pose.sigma_yaw, 4),
                "scale_mode": self.pose.scale_mode.value,
                "scale_uncertainty": round(self.pose.scale_uncertainty, 4),
            },
            "landmark_count": len(self.landmarks_3d),
            "obstacles": [{"x": x, "y": y, "r": r} for x, y, r in self.obstacles_2d],
            "boundaries": self.boundaries,
        }

    def to_json(self) -> str:
        return json.dumps(self.to_protocol_dict())
