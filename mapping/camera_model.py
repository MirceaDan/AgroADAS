"""Wide-angle monocular RGB/IR camera intrinsics and distortion model."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import cv2
import numpy as np


@dataclass(frozen=True)
class WideAngleCameraModel:
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    k1: float = -0.28
    k2: float = 0.09
    p1: float = 0.0
    p2: float = 0.0
    k3: float = -0.015
    ir_capable: bool = True

    @property
    def camera_matrix(self) -> np.ndarray:
        return np.array(
            [[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )

    @property
    def dist_coeffs(self) -> np.ndarray:
        return np.array([self.k1, self.k2, self.p1, self.p2, self.k3], dtype=np.float64)

    def undistort_image(self, image: np.ndarray) -> np.ndarray:
        """Remove wide-angle radial/tangential distortion before VO/SLAM."""
        return cv2.undistort(image, self.camera_matrix, self.dist_coeffs)

    def undistort_points(self, pts_uv: np.ndarray) -> np.ndarray:
        """Undistort Nx2 pixel coordinates to normalized camera coordinates."""
        if pts_uv.size == 0:
            return np.empty((0, 2), dtype=np.float64)
        pts = np.asarray(pts_uv, dtype=np.float64).reshape(-1, 1, 2)
        undist = cv2.undistortPoints(pts, self.camera_matrix, self.dist_coeffs)
        return undist.reshape(-1, 2)

    def project_point(self, pt_cam_xyz: np.ndarray) -> Tuple[float, float]:
        """Project a 3D point in camera frame (X right, Y down, Z forward) to pixel (u, v)."""
        x, y, z = float(pt_cam_xyz[0]), float(pt_cam_xyz[1]), max(1e-6, float(pt_cam_xyz[2]))
        u = self.fx * (x / z) + self.cx
        v = self.fy * (y / z) + self.cy
        return u, v
