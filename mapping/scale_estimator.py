"""Metric scale estimation fusing monocular VO with wheel odometry and IMU."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Optional

import numpy as np


class ScaleMode(str, Enum):
    UNKNOWN = "UNKNOWN"
    RELATIVE = "RELATIVE"
    METRIC = "METRIC"


@dataclass
class MotionMeasurement:
    timestamp_ms: int
    wheel_linear_mps: Optional[float] = None
    wheel_angular_radps: Optional[float] = None
    imu_yaw_rate_radps: Optional[float] = None


@dataclass
class ScaledMotionEstimate:
    delta_x: float
    delta_y: float
    delta_yaw: float
    scale_mode: ScaleMode
    scale_factor: float
    scale_uncertainty: float


class MetricScaleEstimator:
    """Combines unit-scale monocular VO with wheel odometry and IMU yaw rate.

    Clearly distinguishes unscaled RELATIVE monocular motion from METRIC localization.
    """

    def __init__(self, alpha: float = 0.25):
        self.alpha = alpha
        self._scale_estimate: Optional[float] = None
        self._scale_uncertainty: float = 1.0

    def fuse(
        self,
        dt_s: float,
        vo_delta_t_unit: np.ndarray,
        vo_delta_yaw: float,
        motion: Optional[MotionMeasurement],
    ) -> ScaledMotionEstimate:
        vo_norm = float(np.linalg.norm(vo_delta_t_unit))

        if motion is not None and motion.wheel_linear_mps is not None and dt_s > 0.0:
            metric_dist = abs(motion.wheel_linear_mps) * dt_s
            if vo_norm > 1e-4 and metric_dist > 1e-4:
                inst_scale = metric_dist / vo_norm
                if self._scale_estimate is None:
                    self._scale_estimate = inst_scale
                    self._scale_uncertainty = 0.25
                else:
                    self._scale_estimate = (1.0 - self.alpha) * self._scale_estimate + self.alpha * inst_scale
                    self._scale_uncertainty = max(0.03, self._scale_uncertainty * 0.92)

            yaw_rate = (
                motion.imu_yaw_rate_radps
                if motion.imu_yaw_rate_radps is not None
                else (motion.wheel_angular_radps or 0.0)
            )
            fused_yaw = 0.7 * (yaw_rate * dt_s) + 0.3 * vo_delta_yaw
            dx = motion.wheel_linear_mps * dt_s
            return ScaledMotionEstimate(
                delta_x=dx,
                delta_y=0.0,
                delta_yaw=fused_yaw,
                scale_mode=ScaleMode.METRIC,
                scale_factor=self._scale_estimate if self._scale_estimate is not None else 1.0,
                scale_uncertainty=self._scale_uncertainty,
            )

        # No wheel odometry available -> explicitly RELATIVE monocular motion
        return ScaledMotionEstimate(
            delta_x=float(vo_delta_t_unit[2]) if vo_delta_t_unit.size >= 3 else 0.0,
            delta_y=float(-vo_delta_t_unit[0]) if vo_delta_t_unit.size >= 3 else 0.0,
            delta_yaw=vo_delta_yaw,
            scale_mode=ScaleMode.RELATIVE,
            scale_factor=1.0,
            scale_uncertainty=1.0,
        )
