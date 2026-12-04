"""Evaluation & CLI tools for experimental Raspberry Pi RSSI ranging.

Reference benchmark:
    Salomon et al., EWSN 2021 (Article20.pdf) reported a 2.87 m outdoor median
    absolute ranging error for RSSI on Raspberry Pi 4B hardware. Treat this as a
    literature reference benchmark, not a guaranteed accuracy level.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import statistics
import time
from typing import Callable, Iterable, List, Optional

from .filters import RssiFilter, ScalarKalmanFilter, SlidingMedianFilter
from .models import LogDistancePathLossModel
from .source import LinuxIwRssiSource
from .estimator import RssiSampleLogger


EWSN2021_RPI4_OUTDOOR_MEDIAN_AE_M = 2.87


@dataclass(frozen=True)
class LabelledRssiSample:
    ground_truth_distance_m: float
    rssi_dbm: float
    orientation: str = ""
    environment: str = ""


@dataclass(frozen=True)
class EvaluationReport:
    filter_name: str
    sample_count: int
    median_abs_error_m: float
    mean_abs_error_m: float
    rmse_m: float
    p50_abs_error_m: float
    p75_abs_error_m: float
    p90_abs_error_m: float
    p95_abs_error_m: float
    reference_ewsn2021_median_ae_m: float = EWSN2021_RPI4_OUTDOOR_MEDIAN_AE_M

    def to_dict(self) -> dict:
        return asdict(self)


def _percentile(sorted_vals: List[float], pct: float) -> float:
    if not sorted_vals:
        raise ValueError("Cannot compute percentile of empty sequence")
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    rank = (pct / 100.0) * (len(sorted_vals) - 1)
    lo = int(math.floor(rank))
    hi = int(math.ceil(rank))
    if lo == hi:
        return sorted_vals[lo]
    frac = rank - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def evaluate_ground_truth(
    samples: Iterable[LabelledRssiSample],
    model: LogDistancePathLossModel,
    filter_factory: Callable[[], RssiFilter] = lambda: SlidingMedianFilter(window_size=9),
) -> EvaluationReport:
    """Evaluate RSSI ranging accuracy against ground-truth distances.

    Resets filter state per distinct (ground_truth_distance_m, orientation, environment)
    segment so static-distance trials do not bleed into one another.
    """
    sample_list = list(samples)
    if not sample_list:
        raise ValueError("At least one labelled sample is required for evaluation")

    filt = filter_factory()
    errors: List[float] = []
    last_group = None

    for s in sample_list:
        group = (s.ground_truth_distance_m, s.orientation, s.environment)
        if group != last_group:
            filt.reset()
            last_group = group
        filtered_rssi = filt.update(s.rssi_dbm)
        est_d = model.estimate_distance_m(filtered_rssi)
        errors.append(abs(est_d - s.ground_truth_distance_m))

    sorted_err = sorted(errors)
    mse = sum(e * e for e in errors) / len(errors)
    return EvaluationReport(
        filter_name=filt.name,
        sample_count=len(errors),
        median_abs_error_m=float(statistics.median(sorted_err)),
        mean_abs_error_m=float(sum(errors) / len(errors)),
        rmse_m=float(math.sqrt(mse)),
        p50_abs_error_m=_percentile(sorted_err, 50.0),
        p75_abs_error_m=_percentile(sorted_err, 75.0),
        p90_abs_error_m=_percentile(sorted_err, 90.0),
        p95_abs_error_m=_percentile(sorted_err, 95.0),
    )


def load_labelled_jsonl(path: str | Path) -> List[LabelledRssiSample]:
    samples: List[LabelledRssiSample] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        if row.get("available") is False or row.get("rssi_dbm") is None:
            continue
        gt = row.get("ground_truth_distance_m")
        if gt is None or float(gt) <= 0.0:
            continue
        samples.append(
            LabelledRssiSample(
                ground_truth_distance_m=float(gt),
                rssi_dbm=float(row["rssi_dbm"]),
                orientation=str(row.get("orientation", "")),
                environment=str(row.get("environment", "")),
            )
        )
    return samples


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="AgroADAS experimental Wi-Fi RSSI ranging CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_probe = sub.add_parser("probe", help="Check whether live Wi-Fi RSSI can be read on this host")
    p_probe.add_argument("--interface", default="wlan0")

    p_collect = sub.add_parser("collect", help="Collect labelled RSSI calibration/evaluation samples")
    p_collect.add_argument("--interface", default="wlan0")
    p_collect.add_argument("--distance-m", type=float, required=True)
    p_collect.add_argument("--count", type=int, default=30)
    p_collect.add_argument("--interval-s", type=float, default=0.5)
    p_collect.add_argument("--orientation", default="portrait")
    p_collect.add_argument("--environment", default="outdoor")
    p_collect.add_argument("--output", required=True)

    p_cal = sub.add_parser("calibrate", help="Fit log-distance path-loss model from labelled JSONL")
    p_cal.add_argument("--input", required=True)
    p_cal.add_argument("--output", required=True)
    p_cal.add_argument("--d0-m", type=float, default=1.0)

    p_eval = sub.add_parser("evaluate", help="Evaluate sliding-median and Kalman filters on labelled JSONL")
    p_eval.add_argument("--input", required=True)
    p_eval.add_argument("--model", required=True)

    args = parser.parse_args(argv)

    if args.cmd == "probe":
        reading = LinuxIwRssiSource(interface=args.interface).read()
        print(json.dumps(reading.to_dict(), indent=2))
        return 0 if reading.available else 2

    if args.cmd == "collect":
        src = LinuxIwRssiSource(interface=args.interface)
        logger = RssiSampleLogger(args.output)
        ok_count = 0
        for _ in range(args.count):
            reading = src.read()
            logger.log(
                reading,
                ground_truth_distance_m=args.distance_m,
                orientation=args.orientation,
                environment=args.environment,
            )
            if reading.available:
                ok_count += 1
            time.sleep(args.interval_s)
        print(json.dumps({"collected": args.count, "available": ok_count, "output": args.output}, indent=2))
        return 0 if ok_count > 0 else 2

    if args.cmd == "calibrate":
        samples = load_labelled_jsonl(args.input)
        model = LogDistancePathLossModel.fit(
            [(s.ground_truth_distance_m, s.rssi_dbm) for s in samples],
            d0_m=args.d0_m,
            notes=f"Fitted from {len(samples)} labelled samples in {args.input}",
        )
        model.save_json(args.output)
        print(json.dumps(asdict(model), indent=2))
        return 0

    if args.cmd == "evaluate":
        samples = load_labelled_jsonl(args.input)
        model = LogDistancePathLossModel.load_json(args.model)
        med = evaluate_ground_truth(samples, model, lambda: SlidingMedianFilter(window_size=9))
        kal = evaluate_ground_truth(samples, model, lambda: ScalarKalmanFilter())
        print(json.dumps({"sliding_median": med.to_dict(), "kalman_1d": kal.to_dict()}, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
