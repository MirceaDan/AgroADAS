"""Reproducible wide-angle monocular VO & sparse 3D mapping evaluation.

Evaluates:
  1. Wide-angle camera calibration & radial/tangential distortion handling
  2. Tracking failure (blank/occluded frame recovery)
  3. Degenerate motion (pure rotation / zero translation)
  4. Scale ambiguity (pure monocular RELATIVE vs wheel+IMU METRIC kept strictly separate)
  5. Multi-frame trajectory drift (ATE RMSE & final drift)
"""

from __future__ import annotations

import json
import math
import sys
from dataclasses import asdict, dataclass
from typing import List, Tuple

import cv2
import numpy as np

from mapping.camera_model import WideAngleCameraModel
from mapping.replay import MappingReplayPipeline, ReplayFrame
from mapping.scale_estimator import MotionMeasurement, ScaleMode
from mapping.visual_odometry import MonocularVisualOdometry


@dataclass
class MappingEvalReport:
    undistortion_reproj_error_px: float
    tracking_failure_handled: bool
    degenerate_zero_motion_finite: bool
    relative_scale_mode: str
    relative_final_x_unscaled: float
    relative_scale_uncertainty: float
    metric_scale_mode: str
    metric_gt_final_x_m: float
    metric_est_final_x_m: float
    metric_ate_rmse_m: float
    metric_final_drift_m: float
    sparse_landmarks_reconstructed: int


def _render_3d_scene_sequence(
    cam: WideAngleCameraModel,
    poses_xyz: List[Tuple[float, float, float]],
    apply_distortion: bool = True,
) -> List[np.ndarray]:
    """Render a deterministic 3D scene of textured landmarks from known camera poses."""
    rng = np.random.default_rng(1234)
    # 3D points distributed ahead of the robot in world frame (X right, Y down, Z forward)
    pts_x = rng.uniform(-6.0, 6.0, size=240)
    pts_y = rng.uniform(-2.5, 2.5, size=240)
    pts_z = rng.uniform(3.0, 14.0, size=240)
    world_pts = np.stack([pts_x, pts_y, pts_z], axis=1)
    colors = rng.integers(90, 255, size=(240, 3))
    radii = rng.integers(5, 11, size=240)

    frames: List[np.ndarray] = []
    K = cam.camera_matrix
    dist = cam.dist_coeffs if apply_distortion else np.zeros(5, dtype=np.float64)

    for (cx, cy, cz) in poses_xyz:
        img = np.zeros((cam.height, cam.width, 3), dtype=np.uint8)
        cam_pts = world_pts - np.array([cx, cy, cz], dtype=np.float64)
        in_front = cam_pts[:, 2] > 0.5
        valid_pts = cam_pts[in_front]
        valid_cols = colors[in_front]
        valid_rads = radii[in_front]
        if valid_pts.shape[0] > 0:
            proj, _ = cv2.projectPoints(
                valid_pts.reshape(-1, 1, 3),
                np.zeros((3, 1), dtype=np.float64),
                np.zeros((3, 1), dtype=np.float64),
                K,
                dist,
            )
            uvs = proj.reshape(-1, 2)
            for (u, v), col, rad in zip(uvs, valid_cols, valid_rads):
                ui, vi = int(round(u)), int(round(v))
                if 0 <= ui < cam.width and 0 <= vi < cam.height:
                    cv2.circle(img, (ui, vi), int(rad), tuple(int(c) for c in col), -1)
        frames.append(img)
    return frames


def run_evaluation() -> MappingEvalReport:
    cam = WideAngleCameraModel(
        width=640, height=480, fx=320.0, fy=320.0, cx=320.0, cy=240.0,
        k1=-0.28, k2=0.09, p1=0.0, p2=0.0, k3=-0.015,
    )

    # 1. Calibration & wide-angle distortion round-trip check
    pt3d = np.array([[[1.2, -0.5, 4.0]]], dtype=np.float64)
    distorted_uv, _ = cv2.projectPoints(pt3d, np.zeros((3, 1)), np.zeros((3, 1)), cam.camera_matrix, cam.dist_coeffs)
    undist_norm = cam.undistort_points(distorted_uv.reshape(-1, 2))
    expected_norm = np.array([[1.2 / 4.0, -0.5 / 4.0]])
    reproj_err_px = float(np.linalg.norm((undist_norm - expected_norm) * np.array([cam.fx, cam.fy])))

    # 2. Multi-frame forward motion sequence (10 frames, 0.25 m/step -> 2.25 m ground truth)
    dt_s = 0.5
    step_m = 0.25
    gt_poses = [(0.0, 0.0, i * step_m) for i in range(10)]
    frames_distorted = _render_3d_scene_sequence(cam, gt_poses, apply_distortion=True)

    # 2a. Pure monocular RELATIVE replay (no wheel odometry)
    rel_pipe = MappingReplayPipeline(cam)
    rel_snaps = rel_pipe.replay(
        [ReplayFrame(timestamp_ms=1000 + i * 500, image=img, motion=None) for i, img in enumerate(frames_distorted)],
        undistort=True,
    )

    # 2b. Wheel + IMU METRIC replay (kept strictly separate from RELATIVE)
    met_pipe = MappingReplayPipeline(cam)
    met_frames = []
    for i, img in enumerate(frames_distorted):
        v = step_m / dt_s if i > 0 else 0.0
        met_frames.append(
            ReplayFrame(
                timestamp_ms=1000 + i * 500,
                image=img,
                motion=MotionMeasurement(timestamp_ms=1000 + i * 500, wheel_linear_mps=v, imu_yaw_rate_radps=0.0),
            )
        )
    met_snaps = met_pipe.replay(met_frames, undistort=True)

    gt_xs = [i * step_m for i in range(10)]
    est_xs = [s["pose"]["x"] for s in met_snaps]
    ate_rmse = math.sqrt(sum((e - g) ** 2 for e, g in zip(est_xs, gt_xs)) / len(gt_xs))
    final_drift = abs(est_xs[-1] - gt_xs[-1])

    # 3. Tracking failure (blank/occluded frame)
    vo_fail = MonocularVisualOdometry(cam)
    _ = vo_fail.process_frame(frames_distorted[0], undistort=True)
    blank = np.zeros((cam.height, cam.width, 3), dtype=np.uint8)
    fail_res = vo_fail.process_frame(blank, undistort=True)
    tracking_failure_handled = (not fail_res.valid) and (fail_res.position_uncertainty_rel >= 1.0)

    # 4. Degenerate motion (identical / zero-translation frame)
    vo_deg = MonocularVisualOdometry(cam)
    _ = vo_deg.process_frame(frames_distorted[0], undistort=True)
    deg_res = vo_deg.process_frame(frames_distorted[0], undistort=True)
    deg_finite = bool(
        np.all(np.isfinite(deg_res.delta_rotation))
        and np.all(np.isfinite(deg_res.delta_translation_unit))
    )

    return MappingEvalReport(
        undistortion_reproj_error_px=round(reproj_err_px, 4),
        tracking_failure_handled=tracking_failure_handled,
        degenerate_zero_motion_finite=deg_finite,
        relative_scale_mode=rel_snaps[-1]["pose"]["scale_mode"],
        relative_final_x_unscaled=round(rel_snaps[-1]["pose"]["x"], 4),
        relative_scale_uncertainty=rel_snaps[-1]["pose"]["scale_uncertainty"],
        metric_scale_mode=met_snaps[-1]["pose"]["scale_mode"],
        metric_gt_final_x_m=round(gt_xs[-1], 4),
        metric_est_final_x_m=round(est_xs[-1], 4),
        metric_ate_rmse_m=round(ate_rmse, 4),
        metric_final_drift_m=round(final_drift, 4),
        sparse_landmarks_reconstructed=len(met_pipe.world_map.landmarks_3d),
    )


def main() -> int:
    report = run_evaluation()
    print(json.dumps(asdict(report), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
