"""Hand gesture recognition interface for FOLLOW_ACTIVATE and high-priority OPEN_PALM_STOP."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List

import numpy as np

from perception.common.types import (
    HandGestureEvent,
    HandGestureType,
    ModelWeightStatus,
    TrackedPerson,
)


class HandGestureRecognizer(ABC):
    """Independent gesture model interface (e.g., MediaPipe Hands / TFLite / ONNX classifier)."""

    @property
    @abstractmethod
    def weight_status(self) -> ModelWeightStatus:
        ...

    @abstractmethod
    def recognize(
        self,
        frame_bgr: np.ndarray,
        persons: List[TrackedPerson],
        timestamp_ms: int,
    ) -> List[HandGestureEvent]:
        ...


class UnweightedGestureRecognizerStub(HandGestureRecognizer):
    """Honest stub when gesture model weights are not yet provisioned."""

    @property
    def weight_status(self) -> ModelWeightStatus:
        return ModelWeightStatus.MISSING_WEIGHTS

    def recognize(
        self,
        frame_bgr: np.ndarray,
        persons: List[TrackedPerson],
        timestamp_ms: int,
    ) -> List[HandGestureEvent]:
        return []


class ReplayGestureRecognizer(HandGestureRecognizer):
    """Deterministic replay backend for testing Follow Me activation & open-palm STOP."""

    def __init__(self, scripted_events: dict[int, List[HandGestureEvent]]):
        self._events = scripted_events

    @property
    def weight_status(self) -> ModelWeightStatus:
        return ModelWeightStatus.CLASSICAL_HEURISTIC

    def recognize(
        self,
        frame_bgr: np.ndarray,
        persons: List[TrackedPerson],
        timestamp_ms: int,
    ) -> List[HandGestureEvent]:
        return list(self._events.get(timestamp_ms, []))
