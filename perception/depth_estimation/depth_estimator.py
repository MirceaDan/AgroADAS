"""Monocular depth estimation interface with explicit per-pixel uncertainty."""

from __future__ import annotations

import argparse
import importlib.util
import sys
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from mapping.scale_estimator import ScaleMode
from perception.common.types import (
    MissingWeightsError,
    ModelBackendKind,
    ModelWeightStatus,
    UnsupportedHardwareError,
    preprocess_image_nchw,
    validate_model_file,
)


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
    """Abstract monocular depth estimator.

    Input contract: BGR uint8 ndarray [H, W, 3], optional metric_scale float
    Output contract: DepthEstimationOutput (depth_map, uncertainty_map, ScaleMode).
    """

    @property
    @abstractmethod
    def backend_kind(self) -> ModelBackendKind:
        ...

    @property
    @abstractmethod
    def weight_status(self) -> ModelWeightStatus:
        ...

    @abstractmethod
    def estimate(self, frame_bgr: np.ndarray, metric_scale: float | None = None) -> DepthEstimationOutput:
        ...


class OnnxDepthEstimator(MonocularDepthEstimator):
    """Pretrained monocular neural depth estimator loader (e.g. Depth-Anything-V2-Small ONNX)."""

    def __init__(self, model_path: Optional[Path], device: str = "cpu", input_size: tuple[int, int] = (518, 518)):
        self.model_path = validate_model_file(model_path, "OnnxDepthEstimator")
        if device not in ("cpu",):
            raise UnsupportedHardwareError(f"Accelerator '{device}' is not supported on this host")
        if importlib.util.find_spec("onnxruntime") is None:
            raise UnsupportedHardwareError("onnxruntime is not installed in this Python environment")
        import onnxruntime as ort  # type: ignore

        self._session = ort.InferenceSession(str(self.model_path), providers=["CPUExecutionProvider"])
        self._input_name = self._session.get_inputs()[0].name
        self._input_size = input_size

    @property
    def backend_kind(self) -> ModelBackendKind:
        return ModelBackendKind.PRETRAINED_NEURAL

    @property
    def weight_status(self) -> ModelWeightStatus:
        return ModelWeightStatus.PRETRAINED_VERIFIED

    def estimate(self, frame_bgr: np.ndarray, metric_scale: float | None = None) -> DepthEstimationOutput:
        h, w = frame_bgr.shape[:2]
        tensor = preprocess_image_nchw(frame_bgr, self._input_size[0], self._input_size[1])
        pred = self._session.run(None, {self._input_name: tensor})[0].squeeze()
        depth_resized = cv2.resize(pred.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
        scale = float(metric_scale) if metric_scale is not None else 1.0
        depth_map = np.maximum(0.0, depth_resized * scale)
        uncertainty = np.where(depth_map > 0.0, 0.20 + 0.12 * depth_map, 10.0).astype(np.float32)
        return DepthEstimationOutput(
            depth_map=depth_map,
            uncertainty_map=uncertainty,
            scale_mode=ScaleMode.METRIC if metric_scale is not None else ScaleMode.RELATIVE,
            weight_status=self.weight_status,
        )


class GroundPlaneDepthBaseline(MonocularDepthEstimator):
    """Calibrated flat-ground-plane geometric baseline with high explicit uncertainty."""

    def __init__(self, camera_height_m: float = 0.45, fy: float = 320.0, cy: float = 240.0):
        self.camera_height_m = camera_height_m
        self.fy = fy
        self.cy = cy

    @property
    def backend_kind(self) -> ModelBackendKind:
        return ModelBackendKind.CLASSICAL_ALGORITHM

    @property
    def weight_status(self) -> ModelWeightStatus:
        return ModelWeightStatus.CLASSICAL_HEURISTIC

    def estimate(self, frame_bgr: np.ndarray, metric_scale: float | None = None) -> DepthEstimationOutput:
        h, w = frame_bgr.shape[:2]
        rows = np.arange(h, dtype=np.float32)[:, None]
        denom = np.maximum(rows - self.cy, 1.0)
        depth_col = np.where(rows > self.cy + 5.0, (self.camera_height_m * self.fy) / denom, 0.0)
        depth_map = np.repeat(np.clip(depth_col, 0.0, 25.0), w, axis=1).astype(np.float32)

        uncertainty = np.where(depth_map > 0.0, 0.25 + 0.15 * depth_map, 10.0).astype(np.float32)
        return DepthEstimationOutput(
            depth_map=depth_map,
            uncertainty_map=uncertainty,
            scale_mode=ScaleMode.METRIC if metric_scale is not None else ScaleMode.RELATIVE,
            weight_status=self.weight_status,
        )


def main() -> int:
    parser = argparse.ArgumentParser(description="AgroADAS Monocular Depth Estimation CLI")
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--backend", choices=["classical", "onnx"], default="classical")
    parser.add_argument("--weights", type=Path, default=None)
    args = parser.parse_args()

    img = cv2.imread(str(args.image))
    if img is None:
        print(f"Error: cannot read image {args.image}", file=sys.stderr)
        return 2
    est: MonocularDepthEstimator = (
        GroundPlaneDepthBaseline(cy=img.shape[0] / 2.0)
        if args.backend == "classical"
        else OnnxDepthEstimator(args.weights)
    )
    out = est.estimate(img, metric_scale=None)
    print(f"backend={est.backend_kind.value} scale={out.scale_mode.value} min_fwd={out.min_forward_depth:.2f} mean_unc={out.mean_uncertainty:.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
