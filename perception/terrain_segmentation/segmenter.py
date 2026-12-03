"""Terrain semantic segmentation module preserving AgroADAS SBCWL classes and Phi(B) operator.

Existing AgroADAS classes preserved from train/utils.py:
    0: background
    1: unplowed
    2: plowed
Extended garden classes:
    3: lawn_uncut
    4: lawn_cut
    5: snow_covered
    6: snow_cleared
    7: obstacle
"""

from __future__ import annotations

import argparse
import sys
from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np

from perception.common.types import (
    MissingWeightsError,
    ModelBackendKind,
    ModelWeightStatus,
    UnsupportedHardwareError,
    preprocess_image_nchw,
    validate_model_file,
)


class TerrainClass(IntEnum):
    BACKGROUND = 0
    UNPLOWED = 1
    PLOWED = 2
    LAWN_UNCUT = 3
    LAWN_CUT = 4
    SNOW_COVERED = 5
    SNOW_CLEARED = 6
    OBSTACLE = 7


@dataclass
class TerrainSegmentationOutput:
    mask: np.ndarray  # [H, W] uint8 TerrainClass IDs
    confidence: np.ndarray  # [H, W] float32 in [0, 1]
    boundary_waypoints_uv: List[Tuple[float, float]]
    weight_status: ModelWeightStatus


def largest_connected_component(binary_mask: np.ndarray) -> np.ndarray:
    """Fixes the missing largest_component() helper referenced by train/phi.py."""
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary_mask.astype(np.uint8), connectivity=8)
    if num_labels <= 1:
        return binary_mask.astype(np.uint8)
    largest_idx = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return (labels == largest_idx).astype(np.uint8)


def extract_boundary_waypoints(label_map: np.ndarray, num_waypoints: int = 3) -> List[Tuple[float, float]]:
    """Boundary-to-Waypoint Operator Phi(B) compatible with train/phi.py.

    Extracts the largest semantic boundary (e.g., between unplowed=1 and plowed=2),
    orders from bottom-center (closest to robot) upward, and samples N waypoints (u, v).
    """
    labels = label_map.astype(np.uint8)
    h, w = labels.shape[:2]
    kernel = np.ones((3, 3), np.uint8)
    boundary = (cv2.dilate(labels, kernel) != cv2.erode(labels, kernel)).astype(np.uint8)
    boundary = largest_connected_component(boundary)
    pts = np.argwhere(boundary > 0)
    if len(pts) < 2:
        return [(w / 2.0, h * (0.9 - i * 0.1)) for i in range(num_waypoints)]

    # Order bottom-to-top (descending row) for deterministic forward lookahead
    order = np.argsort(-pts[:, 0])
    ordered = pts[order]
    indices = np.linspace(0, len(ordered) - 1, num_waypoints).astype(int)
    return [(float(ordered[i, 1]), float(ordered[i, 0])) for i in indices]


class TerrainSegmenter(ABC):
    """Abstract interface for terrain semantic segmentation models.

    Input contract: BGR uint8 ndarray [H, W, 3]
    Output contract: TerrainSegmentationOutput (uint8 mask, float32 confidence, boundary waypoints).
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
    def segment(self, frame_bgr: np.ndarray) -> TerrainSegmentationOutput:
        ...


class TorchScriptTerrainSegmenter(TerrainSegmenter):
    """Project-trained AgriBoundaryNet TorchScript loader aligned with agroadas_inference/.

    Raises MissingWeightsError if .ts/.pth weights are absent, or UnsupportedHardwareError
    if PyTorch runtime or requested accelerator is unavailable.
    """

    def __init__(self, model_path: Optional[Path], device: str = "cpu", input_size: Tuple[int, int] = (640, 480)):
        self.model_path = validate_model_file(model_path, "TorchScriptTerrainSegmenter")
        if device not in ("cpu",):
            raise UnsupportedHardwareError(f"Accelerator '{device}' is not supported on this host")
        try:
            import torch
            if not hasattr(torch, "jit"):
                raise UnsupportedHardwareError("Installed torch module is incomplete (missing torch.jit)")
        except UnsupportedHardwareError:
            raise
        except Exception as exc:
            raise UnsupportedHardwareError(f"PyTorch runtime unavailable: {exc}") from exc
        self._torch = torch
        self._model = torch.jit.load(str(self.model_path), map_location="cpu")
        self._model.eval()
        self._input_size = input_size

    @property
    def backend_kind(self) -> ModelBackendKind:
        return ModelBackendKind.PROJECT_TRAINED_NEURAL

    @property
    def weight_status(self) -> ModelWeightStatus:
        return ModelWeightStatus.PRETRAINED_VERIFIED

    def segment(self, frame_bgr: np.ndarray) -> TerrainSegmentationOutput:
        tensor_np = preprocess_image_nchw(frame_bgr, self._input_size[0], self._input_size[1])
        with self._torch.no_grad():
            out = self._model(self._torch.from_numpy(tensor_np))
        seg = out[0] if isinstance(out, (tuple, list)) else out
        probs = self._torch.softmax(seg.squeeze(0), dim=0).cpu().numpy()
        mask = np.argmax(probs, axis=0).astype(np.uint8)
        conf = np.max(probs, axis=0).astype(np.float32)
        waypoints = extract_boundary_waypoints(mask, num_waypoints=3)
        return TerrainSegmentationOutput(mask=mask, confidence=conf, boundary_waypoints_uv=waypoints, weight_status=self.weight_status)


class UnweightedTerrainSegmenterStub(TerrainSegmenter):
    """Honest stub when trained AgriBoundaryNet (.pth/.ts) weights are not present."""

    @property
    def backend_kind(self) -> ModelBackendKind:
        return ModelBackendKind.STUB_MISSING_WEIGHTS

    @property
    def weight_status(self) -> ModelWeightStatus:
        return ModelWeightStatus.MISSING_WEIGHTS

    def segment(self, frame_bgr: np.ndarray) -> TerrainSegmentationOutput:
        h, w = frame_bgr.shape[:2]
        mask = np.zeros((h, w), dtype=np.uint8)
        conf = np.zeros((h, w), dtype=np.float32)
        return TerrainSegmentationOutput(
            mask=mask,
            confidence=conf,
            boundary_waypoints_uv=[],
            weight_status=self.weight_status,
        )


def main() -> int:
    parser = argparse.ArgumentParser(description="AgroADAS Terrain Segmentation & Phi(B) Waypoint CLI")
    parser.add_argument("--mask", type=Path, default=None, help="Existing semantic mask to run Phi(B) waypoint extraction")
    parser.add_argument("--image", type=Path, default=None, help="RGB image for neural segmentation")
    parser.add_argument("--weights", type=Path, default=None, help="TorchScript .ts model path")
    args = parser.parse_args()

    if args.mask is not None:
        mask = cv2.imread(str(args.mask), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            print(f"Error: cannot read mask {args.mask}", file=sys.stderr)
            return 2
        wps = extract_boundary_waypoints(mask, num_waypoints=3)
        print(f"backend={ModelBackendKind.CLASSICAL_ALGORITHM.value} waypoints={wps}")
        return 0

    if args.image is None:
        print("Error: provide --mask or --image", file=sys.stderr)
        return 2
    img = cv2.imread(str(args.image))
    if img is None:
        print(f"Error: cannot read image {args.image}", file=sys.stderr)
        return 2
    seg = TorchScriptTerrainSegmenter(args.weights)
    out = seg.segment(img)
    print(f"backend={seg.backend_kind.value} waypoints={out.boundary_waypoints_uv}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
