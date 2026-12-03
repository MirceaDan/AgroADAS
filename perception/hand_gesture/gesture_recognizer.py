"""Hand gesture recognition interface for FOLLOW_ACTIVATE and high-priority OPEN_PALM_STOP.

Input contract:
    - frame_bgr: uint8 ndarray [H, W, 3]
    - persons: List[TrackedPerson]
    - timestamp_ms: int
Output contract:
    - List[HandGestureEvent] with gesture in {NONE, FOLLOW_ACTIVATE, OPEN_PALM_STOP}
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from abc import ABC, abstractmethod
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np

from perception.common.types import (
    HandGestureEvent,
    HandGestureType,
    MissingWeightsError,
    ModelBackendKind,
    ModelWeightStatus,
    TrackedPerson,
    UnsupportedHardwareError,
    preprocess_image_nchw,
    validate_model_file,
)


class HandGestureRecognizer(ABC):
    """Independent gesture model interface (e.g., MediaPipe Hands / TFLite / ONNX classifier)."""

    @property
    @abstractmethod
    def backend_kind(self) -> ModelBackendKind:
        ...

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


class OnnxHandGestureRecognizer(HandGestureRecognizer):
    """Neural hand-gesture classifier loader (ONNX Runtime).

    Raises MissingWeightsError if weights are absent, or UnsupportedHardwareError
    if onnxruntime or the requested accelerator is unavailable.
    """

    def __init__(self, model_path: Optional[Path], device: str = "cpu", input_size: tuple[int, int] = (224, 224)):
        self.model_path = validate_model_file(model_path, "OnnxHandGestureRecognizer")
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
        return ModelBackendKind.PROJECT_TRAINED_NEURAL

    @property
    def weight_status(self) -> ModelWeightStatus:
        return ModelWeightStatus.PRETRAINED_VERIFIED

    def recognize(
        self,
        frame_bgr: np.ndarray,
        persons: List[TrackedPerson],
        timestamp_ms: int,
    ) -> List[HandGestureEvent]:
        tensor = preprocess_image_nchw(frame_bgr, self._input_size[0], self._input_size[1])
        logits = self._session.run(None, {self._input_name: tensor})[0]
        probs = np.exp(logits - np.max(logits))
        probs = probs / np.sum(probs)
        idx = int(np.argmax(probs))
        mapping = {0: HandGestureType.NONE, 1: HandGestureType.FOLLOW_ACTIVATE, 2: HandGestureType.OPEN_PALM_STOP}
        gesture = mapping.get(idx, HandGestureType.NONE)
        if gesture == HandGestureType.NONE:
            return []
        tid = persons[0].track_id if persons else -1
        return [HandGestureEvent(gesture=gesture, associated_track_id=tid, confidence=float(probs.flat[idx]), timestamp_ms=timestamp_ms)]


class UnweightedGestureRecognizerStub(HandGestureRecognizer):
    """Honest stub when gesture model weights are not yet provisioned."""

    @property
    def backend_kind(self) -> ModelBackendKind:
        return ModelBackendKind.STUB_MISSING_WEIGHTS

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
    """Deterministic simulation/replay injector for testing STOP & Follow Me state machines.

    NOTE: This is NOT real-world visual gesture recognition.
    """

    def __init__(self, scripted_events: dict[int, List[HandGestureEvent]]):
        self._events = scripted_events

    @property
    def backend_kind(self) -> ModelBackendKind:
        return ModelBackendKind.CLASSICAL_ALGORITHM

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


def main() -> int:
    parser = argparse.ArgumentParser(description="AgroADAS Hand Gesture Recognition Inference CLI")
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--weights", type=Path, default=None)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    img = cv2.imread(str(args.image))
    if img is None:
        print(f"Error: cannot read image {args.image}", file=sys.stderr)
        return 2
    rec = OnnxHandGestureRecognizer(args.weights, device=args.device)
    events = rec.recognize(img, [], timestamp_ms=1000)
    print(f"backend={rec.backend_kind.value} events={len(events)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
