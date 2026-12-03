"""Shared typed perception interfaces aligned with core/include/agroadas/perception_types.hpp."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np


class MissingWeightsError(FileNotFoundError):
    """Raised when a neural perception backend is invoked without required weight files."""


class UnsupportedHardwareError(RuntimeError):
    """Raised when a requested runtime or hardware accelerator (e.g. CUDA, Hailo) is unavailable."""


class ModelBackendKind(str, Enum):
    CLASSICAL_ALGORITHM = "CLASSICAL_ALGORITHM"
    PRETRAINED_NEURAL = "PRETRAINED_NEURAL"
    PROJECT_TRAINED_NEURAL = "PROJECT_TRAINED_NEURAL"
    STUB_MISSING_WEIGHTS = "STUB_MISSING_WEIGHTS"


class ModelWeightStatus(str, Enum):
    PRETRAINED_VERIFIED = "PRETRAINED_VERIFIED"
    MISSING_WEIGHTS = "MISSING_WEIGHTS"
    CLASSICAL_HEURISTIC = "CLASSICAL_HEURISTIC"


def preprocess_image_nchw(
    frame_bgr: np.ndarray,
    width: int,
    height: int,
    mean: Tuple[float, float, float] = (0.485, 0.456, 0.406),
    std: Tuple[float, float, float] = (0.229, 0.224, 0.225),
) -> np.ndarray:
    """Shared deterministic BGR->RGB resize, normalize, NCHW float32 preprocessing."""
    if frame_bgr is None or frame_bgr.size == 0:
        raise ValueError("Input frame is empty")
    resized = cv2.resize(frame_bgr, (width, height), interpolation=cv2.INTER_LINEAR)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    m = np.array(mean, dtype=np.float32).reshape(1, 1, 3)
    s = np.array(std, dtype=np.float32).reshape(1, 1, 3)
    norm = (rgb - m) / s
    return np.ascontiguousarray(norm.transpose(2, 0, 1)[None, :, :, :], dtype=np.float32)


def validate_model_file(model_path: Optional[Path], model_label: str) -> Path:
    """Validate that a neural model artifact exists on disk before loading."""
    if model_path is None or not Path(model_path).is_file():
        raise MissingWeightsError(
            f"{model_label}: required model weights not found at '{model_path}'. "
            "No randomly initialized fallback is permitted."
        )
    return Path(model_path)


@dataclass
class BBox2D:
    x: float
    y: float
    width: float
    height: float

    @property
    def center(self) -> Tuple[float, float]:
        return (self.x + 0.5 * self.width, self.y + 0.5 * self.height)

    def iou(self, other: "BBox2D") -> float:
        x1 = max(self.x, other.x)
        y1 = max(self.y, other.y)
        x2 = min(self.x + self.width, other.x + other.width)
        y2 = min(self.y + self.height, other.y + other.height)
        inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        union = self.width * self.height + other.width * other.height - inter
        return inter / union if union > 1e-6 else 0.0


@dataclass
class PersonDetection:
    bbox: BBox2D
    confidence: float


@dataclass
class TrackedPerson:
    track_id: int
    bbox: BBox2D
    estimated_distance_m: float
    distance_uncertainty_m: float
    bearing_rad: float
    velocity_mps: float
    confidence: float
    is_stationary: bool
    last_seen_ms: int


class HandGestureType(str, Enum):
    NONE = "NONE"
    FOLLOW_ACTIVATE = "FOLLOW_ACTIVATE"
    OPEN_PALM_STOP = "OPEN_PALM_STOP"


@dataclass
class HandGestureEvent:
    gesture: HandGestureType
    associated_track_id: int
    confidence: float
    timestamp_ms: int


class VoiceCommandType(str, Enum):
    NONE = "NONE"
    STOP = "STOP"


@dataclass
class VoiceCommandEvent:
    command: VoiceCommandType
    confidence: float
    timestamp_ms: int


@dataclass
class Obstacle2D:
    x: float
    y: float
    radius_m: float
    confidence: float
    timestamp_ms: int
