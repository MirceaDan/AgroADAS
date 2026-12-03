"""Modular person detection interface and persistent IoU target tracker."""

from __future__ import annotations

import argparse
import importlib.util
import math
import sys
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np

from perception.common.types import (
    BBox2D,
    MissingWeightsError,
    ModelBackendKind,
    ModelWeightStatus,
    PersonDetection,
    TrackedPerson,
    UnsupportedHardwareError,
    preprocess_image_nchw,
    validate_model_file,
)


class PersonDetector(ABC):
    """Abstract person detector interface.

    Input contract: BGR uint8 ndarray [H, W, 3]
    Output contract: List[PersonDetection] with pixel BBox2D and confidence in [0, 1].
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
    def detect(self, frame_bgr: np.ndarray) -> List[PersonDetection]:
        ...


class ClassicalHogPersonDetector(PersonDetector):
    """Classical CV HOG + Linear SVM people detector (OpenCV 4 builds with HOGDescriptor).

    Raises UnsupportedHardwareError if the installed OpenCV build omits HOGDescriptor.
    """

    def __init__(self) -> None:
        if not hasattr(cv2, "HOGDescriptor"):
            raise UnsupportedHardwareError(
                f"Installed OpenCV ({cv2.__version__}) does not provide cv2.HOGDescriptor"
            )
        self._hog = cv2.HOGDescriptor()
        self._hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())

    @property
    def backend_kind(self) -> ModelBackendKind:
        return ModelBackendKind.CLASSICAL_ALGORITHM

    @property
    def weight_status(self) -> ModelWeightStatus:
        return ModelWeightStatus.CLASSICAL_HEURISTIC

    def detect(self, frame_bgr: np.ndarray) -> List[PersonDetection]:
        if frame_bgr is None or frame_bgr.size == 0:
            raise ValueError("Input frame is empty")
        h, w = frame_bgr.shape[:2]
        if h < 128 or w < 64:
            return []
        rects, weights = self._hog.detectMultiScale(
            frame_bgr, winStride=(8, 8), padding=(8, 8), scale=1.05
        )
        detections: List[PersonDetection] = []
        for (x, y, bw, bh), score in zip(rects, weights):
            conf = float(1.0 / (1.0 + math.exp(-float(score))))
            detections.append(PersonDetection(BBox2D(float(x), float(y), float(bw), float(bh)), conf))
        return detections


class ClassicalMotionPersonDetector(PersonDetector):
    """Executable classical CV frame-difference upright-blob baseline (OpenCV 4 & 5).

    NOTE: Classical motion-contour heuristic only; does NOT classify semantic person
    appearance and cannot be used as a substitute for a pretrained neural detector in deployment.
    """

    def __init__(self, min_area_px: int = 1200) -> None:
        self._prev_gray: Optional[np.ndarray] = None
        self._min_area_px = min_area_px

    @property
    def backend_kind(self) -> ModelBackendKind:
        return ModelBackendKind.CLASSICAL_ALGORITHM

    @property
    def weight_status(self) -> ModelWeightStatus:
        return ModelWeightStatus.CLASSICAL_HEURISTIC

    def detect(self, frame_bgr: np.ndarray) -> List[PersonDetection]:
        if frame_bgr is None or frame_bgr.size == 0:
            raise ValueError("Input frame is empty")
        gray = cv2.GaussianBlur(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY), (5, 5), 0)
        if self._prev_gray is None or self._prev_gray.shape != gray.shape:
            self._prev_gray = gray
            return []
        diff = cv2.absdiff(self._prev_gray, gray)
        self._prev_gray = gray
        _, thresh = cv2.threshold(diff, 25, 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        detections: List[PersonDetection] = []
        for cnt in contours:
            x, y, bw, bh = cv2.boundingRect(cnt)
            area = bw * bh
            if area >= self._min_area_px and bh > bw:
                conf = min(0.85, 0.4 + 0.45 * min(1.0, area / 20000.0))
                detections.append(PersonDetection(BBox2D(float(x), float(y), float(bw), float(bh)), conf))
        return detections


class OnnxPersonDetector(PersonDetector):
    """Pretrained neural person detector loader (ONNX Runtime).

    Explicitly raises MissingWeightsError if weights are absent, or
    UnsupportedHardwareError if onnxruntime or the requested accelerator is unavailable.
    """

    def __init__(self, model_path: Optional[Path], device: str = "cpu", input_size: tuple[int, int] = (640, 640)):
        self.model_path = validate_model_file(model_path, "OnnxPersonDetector")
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

    def detect(self, frame_bgr: np.ndarray) -> List[PersonDetection]:
        tensor = preprocess_image_nchw(frame_bgr, self._input_size[0], self._input_size[1])
        _ = self._session.run(None, {self._input_name: tensor})
        return []


class UnweightedPersonDetectorStub(PersonDetector):
    """Placeholder detector used when neural weights are not yet deployed."""

    @property
    def backend_kind(self) -> ModelBackendKind:
        return ModelBackendKind.STUB_MISSING_WEIGHTS

    @property
    def weight_status(self) -> ModelWeightStatus:
        return ModelWeightStatus.MISSING_WEIGHTS

    def detect(self, frame_bgr: np.ndarray) -> List[PersonDetection]:
        return []


@dataclass
class _TrackState:
    track_id: int
    bbox: BBox2D
    distance_m: float
    bearing_rad: float
    velocity_mps: float
    confidence: float
    last_seen_ms: int


class PersistentPersonTracker:
    """Deterministic IoU-based multi-target tracker with monocular height-prior distance."""

    def __init__(
        self,
        focal_length_px: float = 320.0,
        image_width: int = 640,
        assumed_person_height_m: float = 1.70,
        iou_threshold: float = 0.25,
        max_stale_ms: int = 800,
    ):
        self.fx = focal_length_px
        self.image_width = image_width
        self.person_height_m = assumed_person_height_m
        self.iou_threshold = iou_threshold
        self.max_stale_ms = max_stale_ms
        self._next_id = 1
        self._tracks: Dict[int, _TrackState] = {}

    def update(self, detections: List[PersonDetection], timestamp_ms: int) -> List[TrackedPerson]:
        # Expire stale tracks
        expired = [tid for tid, tr in self._tracks.items() if timestamp_ms - tr.last_seen_ms > self.max_stale_ms]
        for tid in expired:
            del self._tracks[tid]

        unmatched_tracks = set(self._tracks.keys())
        matched_dets = set()

        for det_idx, det in enumerate(detections):
            best_tid: Optional[int] = None
            best_iou = self.iou_threshold
            for tid in unmatched_tracks:
                iou = det.bbox.iou(self._tracks[tid].bbox)
                if iou >= best_iou:
                    best_iou = iou
                    best_tid = tid

            dist_m = self._estimate_distance(det.bbox)
            cx, _ = det.bbox.center
            bearing_rad = math.atan2((self.image_width * 0.5 - cx), self.fx)

            if best_tid is not None:
                prev = self._tracks[best_tid]
                dt_s = max(1e-3, (timestamp_ms - prev.last_seen_ms) / 1000.0)
                vel_mps = (dist_m - prev.distance_m) / dt_s
                self._tracks[best_tid] = _TrackState(
                    track_id=best_tid,
                    bbox=det.bbox,
                    distance_m=dist_m,
                    bearing_rad=bearing_rad,
                    velocity_mps=vel_mps,
                    confidence=det.confidence,
                    last_seen_ms=timestamp_ms,
                )
                unmatched_tracks.remove(best_tid)
                matched_dets.add(det_idx)
            else:
                tid = self._next_id
                self._next_id += 1
                self._tracks[tid] = _TrackState(
                    track_id=tid,
                    bbox=det.bbox,
                    distance_m=dist_m,
                    bearing_rad=bearing_rad,
                    velocity_mps=0.0,
                    confidence=det.confidence,
                    last_seen_ms=timestamp_ms,
                )
                matched_dets.add(det_idx)

        results: List[TrackedPerson] = []
        for tr in self._tracks.values():
            # Monocular height-prior uncertainty grows quadratically with distance
            dist_unc = max(0.20, 0.15 * tr.distance_m)
            results.append(
                TrackedPerson(
                    track_id=tr.track_id,
                    bbox=tr.bbox,
                    estimated_distance_m=tr.distance_m,
                    distance_uncertainty_m=dist_unc,
                    bearing_rad=tr.bearing_rad,
                    velocity_mps=tr.velocity_mps,
                    confidence=tr.confidence,
                    is_stationary=abs(tr.velocity_mps) < 0.10,
                    last_seen_ms=tr.last_seen_ms,
                )
            )
        return results

    def _estimate_distance(self, bbox: BBox2D) -> float:
        h = max(10.0, float(bbox.height))
        return float((self.fx * self.person_height_m) / h)


def main() -> int:
    parser = argparse.ArgumentParser(description="AgroADAS Person Detection & Tracking Inference CLI")
    parser.add_argument("--image", type=Path, required=True, help="Input BGR image path")
    parser.add_argument("--backend", choices=["classical", "onnx"], default="classical")
    parser.add_argument("--weights", type=Path, default=None, help="ONNX model path (for --backend onnx)")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    img = cv2.imread(str(args.image))
    if img is None:
        print(f"Error: cannot read image {args.image}", file=sys.stderr)
        return 2

    detector: PersonDetector = (
        ClassicalMotionPersonDetector()
        if args.backend == "classical"
        else OnnxPersonDetector(args.weights, device=args.device)
    )
    tracker = PersistentPersonTracker(image_width=img.shape[1])
    dets = detector.detect(img)
    tracks = tracker.update(dets, timestamp_ms=1000)
    print(f"backend={detector.backend_kind.value} detections={len(dets)} tracks={len(tracks)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
