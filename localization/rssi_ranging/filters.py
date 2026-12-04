"""Signal filters for noisy Wi-Fi RSSI measurements."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import deque
import statistics
from typing import Deque, Optional


class RssiFilter(ABC):
    """Base interface for scalar RSSI filters."""

    @property
    @abstractmethod
    def name(self) -> str:
        raise NotImplementedError

    @abstractmethod
    def update(self, rssi_dbm: float) -> float:
        raise NotImplementedError

    @abstractmethod
    def reset(self) -> None:
        raise NotImplementedError


class SlidingMedianFilter(RssiFilter):
    """Baseline sliding-window median filter to suppress multipath/outlier RSSI spikes."""

    def __init__(self, window_size: int = 9) -> None:
        if window_size < 1:
            raise ValueError("window_size must be >= 1")
        self._window_size = window_size
        self._window: Deque[float] = deque(maxlen=window_size)

    @property
    def name(self) -> str:
        return f"sliding_median(w={self._window_size})"

    def update(self, rssi_dbm: float) -> float:
        self._window.append(float(rssi_dbm))
        return float(statistics.median(self._window))

    def reset(self) -> None:
        self._window.clear()


class ScalarKalmanFilter(RssiFilter):
    """1D constant-state Kalman filter for smoothing stationary/slowly varying RSSI."""

    def __init__(
        self,
        process_noise_q: float = 0.15,
        measurement_noise_r: float = 9.0,
        initial_variance_p: float = 25.0,
    ) -> None:
        if process_noise_q <= 0.0 or measurement_noise_r <= 0.0 or initial_variance_p <= 0.0:
            raise ValueError("Kalman filter noise parameters must be positive")
        self._q = process_noise_q
        self._r = measurement_noise_r
        self._p0 = initial_variance_p
        self._x: Optional[float] = None
        self._p: float = initial_variance_p

    @property
    def name(self) -> str:
        return f"kalman_1d(q={self._q},r={self._r})"

    def update(self, rssi_dbm: float) -> float:
        z = float(rssi_dbm)
        if self._x is None:
            self._x = z
            self._p = self._p0
            return self._x

        # Predict
        p_pred = self._p + self._q
        # Update
        k = p_pred / (p_pred + self._r)
        self._x = self._x + k * (z - self._x)
        self._p = (1.0 - k) * p_pred
        return self._x

    def reset(self) -> None:
        self._x = None
        self._p = self._p0
