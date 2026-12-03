"""Monocular depth estimation interface with explicit per-pixel uncertainty."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np

from mapping.scale_estimator import ScaleMode
from perception.common.types import ModelWeightStatus


@dataclass
class DepthEstimationOutput:
    depth_map: np.ndarray        # [H, W] float32 (meters if METRIC, inverse/relative units if RELATIVE)
    uncertainty_map: np.ndarray  # [H, W] float32 >= 0 (explicit per-pixel uncertainty)
    scale_mode: ScaleMode
    weight_status: ModelWeightStatus

    @property
    def min_forward_depth(self) -> float:
        h, w = self.depth_map.shape[:2]
        roi = self.depth_map[int(h * 0.45) : int(h * 0.85), int(w * 0.3) : int(w * 0.7)]
        valid = roi[roi > 0.05]
        return float(np.min(valid)) if valid.size > 0 else -1.0

    @property
    def mean_uncertainty(self) -> float:
        return float(np.mean(self.uncertainty_map)) if self.uncertainty_map.size > 0 else 1.0


class MonocularDepthEstimator(ABC):
    """Abstract monocular depth estimator (e.g. Depth-Anything-V2-Small / MiDaS ONNX)."""

    @property
    @abstractmethod
    def weight_status(self) -> ModelWeightStatus:
        ...

    @abstractmethod
    def estimate(self, frame_bgr: np.ndarray, metric_scale: float | None = None) -> DepthEstimationOutput:
        ...


class GroundPlaneDepthBaseline(MonocularDepthEstimator):
    """Calibrated flat-ground-plane geometric baseline with high explicit uncertainty.

    Used only as a deterministic fallback/replay baseline when neural depth weights are absent;
    explicitly reports CLASSICAL_HEURISTIC and large uncertainty on non-ground pixels.
    """

    def __init__(self, camera_height_m: float = 0.45, fy: float = 320.0, cy: float = 240.0):
        self.camera_height_m = camera_height_m
        self.fy = fy
        self.cy = cy

    @property
    def weight_status(self) -> ModelWeightStatus:
        return ModelWeightStatus.CLASSICAL_HEURISTIC

    def estimate(self, frame_bgr: np.ndarray, metric_scale: float | None = None) -> DepthEstimationOutput:
        h, w = frame_bgr.shape[:2]
        rows = np.arange(h, dtype=np.float32)[:, None]
        denom = np.maximum(rows - self.cy, 1.0)
        depth_col = np.where(rows > self.cy + 5.0, (self.camera_height_m * self.fy) / denom, 0.0)
        depth_map = np.repeat(np.clip(depth_col, 0.0, 25.0), w, axis=1).astype(np.float32)

        # Explicit uncertainty: grows with distance and is maxed out above horizon
        uncertainty = np.where(depth_map > 0.0, 0.25 + 0.15 * depth_map, 10.0).astype(np.float32)
        return DepthEstimationOutput(
            depth_map=depth_map,
            uncertainty_map=uncertainty,
            scale_mode=ScaleMode.METRIC if metric_scale is not None else ScaleMode.RELATIVE,
            weight_status=self.weight_status,
        )
