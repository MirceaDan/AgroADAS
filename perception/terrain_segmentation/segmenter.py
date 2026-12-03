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

from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import IntEnum
from typing import List, Tuple

import cv2
import numpy as np

from perception.common.types import ModelWeightStatus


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
    """Abstract interface for terrain semantic segmentation models."""

    @property
    @abstractmethod
    def weight_status(self) -> ModelWeightStatus:
        ...

    @abstractmethod
    def segment(self, frame_bgr: np.ndarray) -> TerrainSegmentationOutput:
        ...


class UnweightedTerrainSegmenterStub(TerrainSegmenter):
    """Honest stub when trained AgriBoundaryNet (.pth/.ts) weights are not present."""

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
