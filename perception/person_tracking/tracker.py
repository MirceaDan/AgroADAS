"""Modular person detection interface and persistent IoU target tracker."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np

from perception.common.types import BBox2D, ModelWeightStatus, PersonDetection, TrackedPerson


class PersonDetector(ABC):
    """Abstract neural person detector interface (e.g., YOLOv8n / MobileNet-SSD / Hailo)."""

    @property
    @abstractmethod
    def weight_status(self) -> ModelWeightStatus:
        ...

    @abstractmethod
    def detect(self, frame_bgr: np.ndarray) -> List[PersonDetection]:
        ...


class UnweightedPersonDetectorStub(PersonDetector):
    """Placeholder detector used when neural weights are not yet deployed.

    Explicitly reports MISSING_WEIGHTS and returns no detections rather than
    fabricating detections from random weights.
    """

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
