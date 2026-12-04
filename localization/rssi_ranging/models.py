"""Data models and log-distance path-loss calibration for RSSI-based ranging."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import Enum
import json
import math
from pathlib import Path
from typing import Iterable, Optional, Tuple


class RssiEstimateStatus(str, Enum):
    UNAVAILABLE = "UNAVAILABLE"
    CALIBRATION_REQUIRED = "CALIBRATION_REQUIRED"
    INSUFFICIENT_SAMPLES = "INSUFFICIENT_SAMPLES"
    ESTIMATED = "ESTIMATED"


@dataclass(frozen=True)
class RssiReading:
    """Single timestamped Wi-Fi RSSI observation with connection metadata."""

    timestamp_s: float
    rssi_dbm: Optional[float]
    interface: str
    available: bool
    ssid: str = ""
    bssid: str = ""
    frequency_mhz: Optional[int] = None
    tx_bitrate_mbps: Optional[float] = None
    source: str = ""
    error: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class LogDistancePathLossModel:
    """Log-distance path-loss model: RSSI(d) = p0_dbm - 10 * n * log10(d / d0_m).

    Reference: Salomon et al., EWSN 2021 (Article20.pdf).
    """

    p0_dbm: float
    path_loss_exponent: float
    d0_m: float = 1.0
    calibrated: bool = True
    notes: str = ""

    def __post_init__(self) -> None:
        if self.d0_m <= 0.0:
            raise ValueError("d0_m must be positive")
        if self.path_loss_exponent <= 0.0:
            raise ValueError("path_loss_exponent must be positive")

    def predict_rssi_dbm(self, distance_m: float) -> float:
        if distance_m <= 0.0:
            raise ValueError("distance_m must be positive")
        return self.p0_dbm - 10.0 * self.path_loss_exponent * math.log10(distance_m / self.d0_m)

    def estimate_distance_m(self, rssi_dbm: float) -> float:
        exponent = (self.p0_dbm - rssi_dbm) / (10.0 * self.path_loss_exponent)
        return self.d0_m * (10.0 ** exponent)

    def propagate_distance_sigma_m(self, distance_m: float, rssi_std_dbm: float) -> float:
        """First-order uncertainty propagation: sigma_d = d * (ln(10) / (10 * n)) * sigma_rssi."""
        return abs(distance_m) * (math.log(10.0) / (10.0 * self.path_loss_exponent)) * max(0.0, rssi_std_dbm)

    @classmethod
    def fit(
        cls,
        labelled_samples: Iterable[Tuple[float, float]],
        d0_m: float = 1.0,
        notes: str = "",
    ) -> "LogDistancePathLossModel":
        """Fit (p0_dbm, path_loss_exponent) via ordinary least squares on (distance_m, rssi_dbm)."""
        pts = [(float(d), float(r)) for d, r in labelled_samples if d > 0.0]
        if len(pts) < 2:
            raise ValueError("At least 2 labelled samples at positive distances are required for calibration")

        xs = [math.log10(d / d0_m) for d, _ in pts]
        ys = [r for _, r in pts]

        mean_x = sum(xs) / len(xs)
        mean_y = sum(ys) / len(ys)
        sxx = sum((x - mean_x) ** 2 for x in xs)
        if sxx < 1e-9:
            raise ValueError("Calibration samples must include at least two distinct distances")

        sxy = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
        slope = sxy / sxx  # slope = -10 * n
        intercept = mean_y - slope * mean_x  # intercept = p0_dbm

        path_loss_n = -slope / 10.0
        if path_loss_n <= 0.0:
            raise ValueError(
                f"Non-physical path-loss exponent fitted (n={path_loss_n:.3f}); "
                "check labelled distances and RSSI polarity"
            )
        return cls(
            p0_dbm=intercept,
            path_loss_exponent=path_loss_n,
            d0_m=d0_m,
            calibrated=True,
            notes=notes,
        )

    def save_json(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load_json(cls, path: str | Path) -> "LogDistancePathLossModel":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(**data)


@dataclass(frozen=True)
class DistanceEstimate:
    """Output of the experimental RSSI distance estimator (scalar proximity only, not 2D position)."""

    status: RssiEstimateStatus
    estimated_distance_m: Optional[float]
    filtered_rssi_dbm: Optional[float]
    raw_rssi_dbm: Optional[float]
    rssi_variance_dbm2: Optional[float]
    distance_uncertainty_m: Optional[float]
    sample_count: int
    filter_name: str
    note: str = ""
