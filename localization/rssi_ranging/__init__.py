"""Experimental RSSI-based Wi-Fi distance estimator for Raspberry Pi 4 <-> Android hotspot.

Primary reference:
    Salomon et al., "Comparison of Channel State Information driven and RSSI-based
    WiFi Distance Estimation", EWSN 2021 (Article20.pdf).

Scope & safety boundary:
    Intended strictly for coarse initial operator proximity assistance while the robot
    is stationary. Do NOT interpret RSSI as a bearing, 2D position, or GPS coordinate,
    and do NOT feed continuous RSSI ranging into autonomous navigation loops.
"""

from .models import DistanceEstimate, LogDistancePathLossModel, RssiEstimateStatus, RssiReading
from .filters import RssiFilter, ScalarKalmanFilter, SlidingMedianFilter
from .source import LinuxIwRssiSource, RssiSource
from .estimator import ProximityCheckResult, RssiDistanceEstimator, RssiSampleLogger
from .evaluate import EvaluationReport, LabelledRssiSample, evaluate_ground_truth

__all__ = [
    "DistanceEstimate",
    "EvaluationReport",
    "LabelledRssiSample",
    "LinuxIwRssiSource",
    "LogDistancePathLossModel",
    "ProximityCheckResult",
    "RssiDistanceEstimator",
    "RssiEstimateStatus",
    "RssiFilter",
    "RssiReading",
    "RssiSampleLogger",
    "RssiSource",
    "ScalarKalmanFilter",
    "SlidingMedianFilter",
    "evaluate_ground_truth",
]
