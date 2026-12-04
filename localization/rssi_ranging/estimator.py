"""Experimental RSSI distance estimator and raw sample logger.

Strictly separate from autonomous navigation and Android UI.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import statistics
from typing import List, Optional

from .filters import RssiFilter, SlidingMedianFilter
from .models import DistanceEstimate, LogDistancePathLossModel, RssiEstimateStatus, RssiReading


class RssiSampleLogger:
    """Append-only JSONL logger preserving raw RSSI readings and optional ground-truth labels."""

    def __init__(self, log_path: str | Path) -> None:
        self._path = Path(log_path)
        self._path.parent.mkdir(parents=True, exist_ok=True)

    @property
    def path(self) -> Path:
        return self._path

    def log(
        self,
        reading: RssiReading,
        ground_truth_distance_m: Optional[float] = None,
        orientation: str = "",
        environment: str = "",
    ) -> None:
        record = reading.to_dict()
        if ground_truth_distance_m is not None:
            record["ground_truth_distance_m"] = float(ground_truth_distance_m)
        if orientation:
            record["orientation"] = orientation
        if environment:
            record["environment"] = environment
        with self._path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record) + "\n")


@dataclass(frozen=True)
class ProximityCheckResult:
    """Coarse initial proximity check (operator standing near stationary robot)."""

    consistent_with_proximity: bool
    status: RssiEstimateStatus
    estimated_distance_m: Optional[float]
    distance_uncertainty_m: Optional[float]
    threshold_m: float
    explanation: str


class RssiDistanceEstimator:
    """Estimates scalar distance from Wi-Fi RSSI using a calibrated log-distance model.

    Explicit limitations:
    - Never fabricates RSSI or reports a distance when measurements are unavailable.
    - Returns scalar distance only (no bearing, no 2D coordinate, no GPS fix).
    - Intended solely for coarse initial proximity assistance while the robot is stationary.
    """

    def __init__(
        self,
        model: Optional[LogDistancePathLossModel] = None,
        rssi_filter: Optional[RssiFilter] = None,
        min_samples: int = 3,
        logger: Optional[RssiSampleLogger] = None,
    ) -> None:
        if min_samples < 1:
            raise ValueError("min_samples must be >= 1")
        self._model = model
        self._filter: RssiFilter = rssi_filter or SlidingMedianFilter(window_size=9)
        self._min_samples = min_samples
        self._logger = logger
        self._raw_readings: List[RssiReading] = []
        self._valid_rssi: List[float] = []
        self._last_filtered_rssi: Optional[float] = None

    @property
    def raw_readings(self) -> List[RssiReading]:
        return list(self._raw_readings)

    @property
    def model(self) -> Optional[LogDistancePathLossModel]:
        return self._model

    def set_model(self, model: LogDistancePathLossModel) -> None:
        self._model = model

    def reset(self) -> None:
        self._raw_readings.clear()
        self._valid_rssi.clear()
        self._last_filtered_rssi = None
        self._filter.reset()

    def ingest(
        self,
        reading: RssiReading,
        ground_truth_distance_m: Optional[float] = None,
        orientation: str = "",
        environment: str = "",
    ) -> DistanceEstimate:
        self._raw_readings.append(reading)
        if self._logger is not None:
            self._logger.log(
                reading,
                ground_truth_distance_m=ground_truth_distance_m,
                orientation=orientation,
                environment=environment,
            )

        if not reading.available or reading.rssi_dbm is None:
            return DistanceEstimate(
                status=RssiEstimateStatus.UNAVAILABLE,
                estimated_distance_m=None,
                filtered_rssi_dbm=self._last_filtered_rssi,
                raw_rssi_dbm=None,
                rssi_variance_dbm2=self._sample_variance(),
                distance_uncertainty_m=None,
                sample_count=len(self._valid_rssi),
                filter_name=self._filter.name,
                note=reading.error or "RSSI measurement unavailable",
            )

        self._valid_rssi.append(float(reading.rssi_dbm))
        self._last_filtered_rssi = self._filter.update(float(reading.rssi_dbm))
        return self.current_estimate(raw_rssi_dbm=float(reading.rssi_dbm))

    def _sample_variance(self) -> Optional[float]:
        if len(self._valid_rssi) < 2:
            return None
        return float(statistics.variance(self._valid_rssi))

    def current_estimate(self, raw_rssi_dbm: Optional[float] = None) -> DistanceEstimate:
        n = len(self._valid_rssi)
        var = self._sample_variance()
        latest_raw = raw_rssi_dbm if raw_rssi_dbm is not None else (self._valid_rssi[-1] if n > 0 else None)

        if n == 0 or self._last_filtered_rssi is None:
            return DistanceEstimate(
                status=RssiEstimateStatus.UNAVAILABLE,
                estimated_distance_m=None,
                filtered_rssi_dbm=None,
                raw_rssi_dbm=None,
                rssi_variance_dbm2=None,
                distance_uncertainty_m=None,
                sample_count=0,
                filter_name=self._filter.name,
                note="No valid RSSI samples collected",
            )

        if self._model is None or not self._model.calibrated:
            return DistanceEstimate(
                status=RssiEstimateStatus.CALIBRATION_REQUIRED,
                estimated_distance_m=None,
                filtered_rssi_dbm=self._last_filtered_rssi,
                raw_rssi_dbm=latest_raw,
                rssi_variance_dbm2=var,
                distance_uncertainty_m=None,
                sample_count=n,
                filter_name=self._filter.name,
                note="Calibrate log-distance path-loss model before estimating distance",
            )

        if n < self._min_samples:
            return DistanceEstimate(
                status=RssiEstimateStatus.INSUFFICIENT_SAMPLES,
                estimated_distance_m=None,
                filtered_rssi_dbm=self._last_filtered_rssi,
                raw_rssi_dbm=latest_raw,
                rssi_variance_dbm2=var,
                distance_uncertainty_m=None,
                sample_count=n,
                filter_name=self._filter.name,
                note=f"Need at least {self._min_samples} samples (have {n})",
            )

        dist_m = self._model.estimate_distance_m(self._last_filtered_rssi)
        rssi_std = math.sqrt(var) if var is not None else 0.0
        sigma_d = self._model.propagate_distance_sigma_m(dist_m, rssi_std) if var is not None else None

        return DistanceEstimate(
            status=RssiEstimateStatus.ESTIMATED,
            estimated_distance_m=dist_m,
            filtered_rssi_dbm=self._last_filtered_rssi,
            raw_rssi_dbm=latest_raw,
            rssi_variance_dbm2=var,
            distance_uncertainty_m=sigma_d,
            sample_count=n,
            filter_name=self._filter.name,
            note="Coarse scalar proximity estimate only (not a bearing or GPS coordinate)",
        )

    def evaluate_initial_proximity(self, expected_max_distance_m: float = 3.0) -> ProximityCheckResult:
        """Check whether the stationary robot's signal is consistent with operator proximity."""
        est = self.current_estimate()
        if est.status != RssiEstimateStatus.ESTIMATED or est.estimated_distance_m is None:
            return ProximityCheckResult(
                consistent_with_proximity=False,
                status=est.status,
                estimated_distance_m=None,
                distance_uncertainty_m=None,
                threshold_m=expected_max_distance_m,
                explanation=est.note,
            )

        consistent = est.estimated_distance_m <= expected_max_distance_m
        msg = (
            f"Signal consistent with operator proximity (~{est.estimated_distance_m:.2f} m <= {expected_max_distance_m:.2f} m). "
            "Operator must manually confirm approximate robot position on the map."
            if consistent
            else f"Estimated distance (~{est.estimated_distance_m:.2f} m) exceeds proximity threshold ({expected_max_distance_m:.2f} m)."
        )
        return ProximityCheckResult(
            consistent_with_proximity=consistent,
            status=est.status,
            estimated_distance_m=est.estimated_distance_m,
            distance_uncertainty_m=est.distance_uncertainty_m,
            threshold_m=expected_max_distance_m,
            explanation=msg,
        )
