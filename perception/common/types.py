"""Shared typed perception interfaces aligned with core/include/agroadas/perception_types.hpp."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional, Tuple


class ModelWeightStatus(str, Enum):
    PRETRAINED_VERIFIED = "PRETRAINED_VERIFIED"
    MISSING_WEIGHTS = "MISSING_WEIGHTS"
    CLASSICAL_HEURISTIC = "CLASSICAL_HEURISTIC"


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
