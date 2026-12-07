"""Validation-split evaluation script for checkpoint selection (keeps test split untouched)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from ultralytics import YOLO


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate tractor detector on validation split")
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--dataset-yaml", type=Path, default=Path("artifacts/tractor_dataset/dataset.yaml"))
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()

    model = YOLO(str(args.weights))
    metrics = model.val(data=str(args.dataset_yaml.resolve()), split="val", imgsz=args.imgsz, workers=0, plots=False)
    report = {
        "weights": str(args.weights),
        "split": "val",
        "imgsz": args.imgsz,
        "precision": float(metrics.box.mp),
        "recall": float(metrics.box.mr),
        "map50": float(metrics.box.map50),
        "map50_95": float(metrics.box.map),
        "per_class": {
            "tractor": {
                "precision": float(metrics.box.p[0]) if len(metrics.box.p) else 0.0,
                "recall": float(metrics.box.r[0]) if len(metrics.box.r) else 0.0,
                "ap50": float(metrics.box.ap50[0]) if len(metrics.box.ap50) else 0.0,
                "ap50_95": float(metrics.box.ap[0]) if len(metrics.box.ap) else 0.0,
            }
        },
        "speed_ms": {k: round(float(v), 3) for k, v in metrics.speed.items()},
    }
    text = json.dumps(report, indent=2)
    print(text)
    if args.out_json:
        args.out_json.write_text(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
