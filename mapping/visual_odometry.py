"""Monocular visual odometry with feature tracking, Essential matrix, and sparse 3D triangulation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import cv2
import numpy as np

from mapping.camera_model import WideAngleCameraModel


@dataclass
class VOResult:
    valid: bool
    num_matches: int
    num_inliers: int
    delta_rotation: np.ndarray = field(default_factory=lambda: np.eye(3, dtype=np.float64))
    delta_translation_unit: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    sparse_points_3d: np.ndarray = field(default_factory=lambda: np.empty((0, 3), dtype=np.float64))
    position_uncertainty_rel: float = 1.0


class MonocularVisualOdometry:
    """Feature-based monocular VO (ORB + BFMatcher + RANSAC Essential Matrix).

    Note: Pure monocular VO recovers translation only up to an unknown scale factor
    (ScaleMode.RELATIVE). Metric scale must be fused via ScaleEstimator using wheel
    odometry or IMU measurements.
    """

    def __init__(self, camera: WideAngleCameraModel, max_features: int = 600):
        self.camera = camera
        self.orb = cv2.ORB_create(nfeatures=max_features)
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
        self._prev_gray: Optional[np.ndarray] = None
        self._prev_kp = None
        self._prev_desc = None

    def reset(self) -> None:
        self._prev_gray = None
        self._prev_kp = None
        self._prev_desc = None

    def process_frame(self, bgr_or_gray: np.ndarray, undistort: bool = True) -> VOResult:
        img = self.camera.undistort_image(bgr_or_gray) if undistort else bgr_or_gray
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img

        kp, desc = self.orb.detectAndCompute(gray, None)
        if self._prev_gray is None or self._prev_desc is None or desc is None or len(kp) < 8:
            self._prev_gray, self._prev_kp, self._prev_desc = gray, kp, desc
            return VOResult(valid=False, num_matches=0, num_inliers=0, position_uncertainty_rel=1.0)

        knn = self.matcher.knnMatch(self._prev_desc, desc, k=2)
        good = []
        for pair in knn:
            if len(pair) == 2 and pair[0].distance < 0.75 * pair[1].distance:
                good.append(pair[0])

        if len(good) < 8:
            self._prev_gray, self._prev_kp, self._prev_desc = gray, kp, desc
            return VOResult(valid=False, num_matches=len(good), num_inliers=0, position_uncertainty_rel=1.0)

        pts1 = np.float64([self._prev_kp[m.queryIdx].pt for m in good])
        pts2 = np.float64([kp[m.trainIdx].pt for m in good])

        E, mask = cv2.findEssentialMat(
            pts1, pts2, self.camera.camera_matrix, method=cv2.RANSAC, prob=0.999, threshold=1.5
        )
        if E is None or mask is None:
            self._prev_gray, self._prev_kp, self._prev_desc = gray, kp, desc
            return VOResult(valid=False, num_matches=len(good), num_inliers=0, position_uncertainty_rel=1.0)

        inliers, R, t, pose_mask = cv2.recoverPose(E, pts1, pts2, self.camera.camera_matrix, mask=mask)

        # Triangulate sparse 3D landmarks in previous camera frame (unit-baseline relative scale)
        sparse_3d = self._triangulate(pts1, pts2, pose_mask, R, t)

        self._prev_gray, self._prev_kp, self._prev_desc = gray, kp, desc
        inlier_ratio = float(inliers) / max(1.0, float(len(good)))
        uncertainty = max(0.05, 1.0 - inlier_ratio)

        return VOResult(
            valid=inliers >= 6,
            num_matches=len(good),
            num_inliers=int(inliers),
            delta_rotation=R,
            delta_translation_unit=t.reshape(3),
            sparse_points_3d=sparse_3d,
            position_uncertainty_rel=uncertainty,
        )

    def _triangulate(
        self,
        pts1: np.ndarray,
        pts2: np.ndarray,
        mask: np.ndarray,
        R: np.ndarray,
        t: np.ndarray,
    ) -> np.ndarray:
        inlier_idx = np.where(mask.ravel() > 0)[0]
        if inlier_idx.size < 4:
            return np.empty((0, 3), dtype=np.float64)

        K = self.camera.camera_matrix
        P1 = K @ np.hstack([np.eye(3), np.zeros((3, 1))])
        P2 = K @ np.hstack([R, t.reshape(3, 1)])

        p1 = pts1[inlier_idx].T
        p2 = pts2[inlier_idx].T
        pts4d = cv2.triangulatePoints(P1, P2, p1, p2)
        w = pts4d[3]
        valid = np.abs(w) > 1e-6
        pts3d = (pts4d[:3, valid] / w[valid]).T
        # Keep points in front of camera within reasonable relative range
        depth_ok = (pts3d[:, 2] > 0.1) & (pts3d[:, 2] < 100.0)
        return pts3d[depth_ok]
