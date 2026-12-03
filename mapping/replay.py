"""Deterministic replay pipeline for recorded image + odometry/IMU sequences."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, List, Optional

import numpy as np

from mapping.camera_model import WideAngleCameraModel
from mapping.map_representation import WorldMap
from mapping.scale_estimator import MetricScaleEstimator, MotionMeasurement
from mapping.visual_odometry import MonocularVisualOdometry


@dataclass
class ReplayFrame:
    timestamp_ms: int
    image: np.ndarray
    motion: Optional[MotionMeasurement] = None


class MappingReplayPipeline:
    """Replays recorded monocular + wheel/IMU sequences into a consistent WorldMap."""

    def __init__(self, camera: WideAngleCameraModel):
        self.camera = camera
        self.vo = MonocularVisualOdometry(camera)
        self.scale_estimator = MetricScaleEstimator()
        self.world_map = WorldMap()
        self._last_ts_ms: Optional[int] = None

    def replay(self, frames: Iterable[ReplayFrame], undistort: bool = True) -> List[dict]:
        snapshots: List[dict] = []
        for frame in frames:
            dt_s = 0.0 if self._last_ts_ms is None else max(0.0, (frame.timestamp_ms - self._last_ts_ms) / 1000.0)
            self._last_ts_ms = frame.timestamp_ms

            vo_res = self.vo.process_frame(frame.image, undistort=undistort)
            vo_yaw = math.atan2(vo_res.delta_rotation[1, 0], vo_res.delta_rotation[0, 0]) if vo_res.valid else 0.0

            est = self.scale_estimator.fuse(
                dt_s=dt_s,
                vo_delta_t_unit=vo_res.delta_translation_unit,
                vo_delta_yaw=vo_yaw,
                motion=frame.motion,
            )
            self.world_map.integrate_motion(
                delta_x=est.delta_x,
                delta_y=est.delta_y,
                delta_yaw=est.delta_yaw,
                scale_mode=est.scale_mode,
                scale_uncertainty=est.scale_uncertainty,
                step_uncertainty=vo_res.position_uncertainty_rel,
            )
            if vo_res.valid:
                self.world_map.add_sparse_landmarks(vo_res.sparse_points_3d, scale=est.scale_factor)

            snapshots.append(self.world_map.to_protocol_dict())
        return snapshots
