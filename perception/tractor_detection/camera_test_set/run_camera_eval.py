#!/usr/bin/env python3
"""Run Android-equivalent ONNX Runtime inference over a camera test-set manifest."""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR.parent))
from export_onnx import decode_android_style, letterbox_android_style  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--onnx", type=Path, default=Path("android/app/src/main/assets/models/tractor_detector.onnx"))
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.45)
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()

    session = ort.InferenceSession(str(args.onnx), providers=["CPUExecutionProvider"])
    in_name = session.get_inputs()[0].name
    base_dir = args.manifest.parent / "images"

    per_cat = defaultdict(lambda: {"total": 0, "detected": 0, "expected_positive": 0})
    results = []
    latencies = []

    with args.manifest.open("r", newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            img_path = base_dir / row["filename"]
            if not img_path.exists():
                results.append({"filename": row["filename"], "category": row["category"], "status": "missing"})
                continue
            im = ImageOps.exif_transpose(Image.open(img_path)).convert("RGB")
            w, h = im.size
            tensor, scale, px, py = letterbox_android_style(im)
            t0 = time.perf_counter()
            out = session.run(None, {in_name: tensor})[0]
            lat_ms = (time.perf_counter() - t0) * 1000.0
            latencies.append(lat_ms)
            dets = decode_android_style(out, scale, px, py, w, h, conf_thr=args.conf, iou_thr=args.iou)

            cat = row["category"]
            has_tractor = int(row["has_tractor"]) == 1
            per_cat[cat]["total"] += 1
            per_cat[cat]["expected_positive"] += int(has_tractor)
            if dets:
                per_cat[cat]["detected"] += 1
            results.append({
                "filename": row["filename"],
                "category": cat,
                "has_tractor": has_tractor,
                "detections": len(dets),
                "top_conf": round(dets[0][4], 4) if dets else None,
                "latency_ms": round(lat_ms, 2),
            })

    summary = {
        "onnx": str(args.onnx),
        "images_evaluated": len(latencies),
        "median_cpu_latency_ms": round(float(np.median(latencies)), 2) if latencies else None,
        "by_category": dict(per_cat),
        "results": results,
    }
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
