"""Final held-out test-set evaluation, size-stratified analysis, failure inspection,
and head-to-head comparison against the baseline (~100-image) detector."""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from ultralytics import YOLO


def _iou_xyxy(a: np.ndarray, b: np.ndarray) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def _load_gt_xyxy(lbl_path: Path, w: int, h: int) -> List[Tuple[np.ndarray, float]]:
    boxes = []
    if not lbl_path.is_file():
        return boxes
    for ln in lbl_path.read_text().splitlines():
        parts = ln.strip().split()
        if len(parts) != 5:
            continue
        cx, cy, bw, bh = map(float, parts[1:])
        x1 = (cx - bw / 2.0) * w
        y1 = (cy - bh / 2.0) * h
        x2 = (cx + bw / 2.0) * w
        y2 = (cy + bh / 2.0) * h
        boxes.append((np.array([x1, y1, x2, y2], dtype=np.float32), bw * bh))
    return boxes


def evaluate_model_on_test(
    weights: Path,
    tractor_class_id: int,
    dataset_dir: Path,
    imgsz: int = 640,
    conf_thresh: float = 0.25,
    iou_thresh: float = 0.50,
) -> dict:
    model = YOLO(str(weights))
    img_dir = dataset_dir / "images" / "test"
    lbl_dir = dataset_dir / "labels" / "test"
    imgs = sorted(img_dir.glob("*.jpg")) + sorted(img_dir.glob("*.png"))

    tp_total = fp_total = fn_total = 0
    neg_imgs = neg_with_fp = 0
    bucket_stats = defaultdict(lambda: {"gt": 0, "tp": 0, "fn": 0})
    rep_tp, rep_fp, rep_fn = [], [], []
    latencies_ms: List[float] = []

    for img_path in imgs:
        t0 = time.perf_counter()
        res = model.predict(source=str(img_path), imgsz=imgsz, conf=conf_thresh, verbose=False)[0]
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        h, w = res.orig_shape
        gt_items = _load_gt_xyxy(lbl_dir / f"{img_path.stem}.txt", w, h)

        preds = []
        if res.boxes is not None and len(res.boxes) > 0:
            xyxy = res.boxes.xyxy.cpu().numpy()
            confs = res.boxes.conf.cpu().numpy()
            clss = res.boxes.cls.cpu().numpy().astype(int)
            for box, c, k in zip(xyxy, confs, clss):
                if k == tractor_class_id:
                    preds.append((box, float(c)))
        preds.sort(key=lambda x: x[1], reverse=True)

        if not gt_items:
            neg_imgs += 1
            if preds:
                neg_with_fp += 1
                fp_total += len(preds)
                if len(rep_fp) < 10:
                    rep_fp.append({"image": img_path.name, "type": "negative_image_fp", "max_conf": round(preds[0][1], 3), "count": len(preds)})
            continue

        matched_gt = set()
        for pbox, pconf in preds:
            best_iou, best_idx = 0.0, -1
            for gi, (gbox, _) in enumerate(gt_items):
                if gi in matched_gt:
                    continue
                iou = _iou_xyxy(pbox, gbox)
                if iou > best_iou:
                    best_iou, best_idx = iou, gi
            if best_iou >= iou_thresh and best_idx >= 0:
                matched_gt.add(best_idx)
                tp_total += 1
                if len(rep_tp) < 10:
                    rep_tp.append({"image": img_path.name, "conf": round(float(pconf), 3), "iou": round(float(best_iou), 3)})
            else:
                fp_total += 1
                if len(rep_fp) < 10:
                    rep_fp.append({"image": img_path.name, "type": "localization_or_extra_fp", "conf": round(float(pconf), 3), "best_iou": round(float(best_iou), 3)})

        for gi, (_, area_norm) in enumerate(gt_items):
            bucket = "small (<4%)" if area_norm < 0.04 else ("medium (4-25%)" if area_norm < 0.25 else "large (>=25%)")
            bucket_stats[bucket]["gt"] += 1
            if gi in matched_gt:
                bucket_stats[bucket]["tp"] += 1
            else:
                bucket_stats[bucket]["fn"] += 1
                fn_total += 1
                if len(rep_fn) < 10:
                    rep_fn.append({"image": img_path.name, "area_bucket": bucket, "area_norm": round(float(area_norm), 4)})

    prec = tp_total / max(1, tp_total + fp_total)
    rec = tp_total / max(1, tp_total + fn_total)
    f1 = 2 * prec * rec / max(1e-9, prec + rec)

    size_recall = {
        b: {
            "gt": s["gt"],
            "tp": s["tp"],
            "fn": s["fn"],
            "recall": round(s["tp"] / max(1, s["gt"]), 4),
        }
        for b, s in bucket_stats.items()
    }

    return {
        "weights": str(weights),
        "weights_bytes": weights.stat().st_size,
        "tractor_class_id": tractor_class_id,
        "test_images": len(imgs),
        "negative_images": neg_imgs,
        "negative_fp_rate": round(neg_with_fp / max(1, neg_imgs), 4),
        "conf_threshold": conf_thresh,
        "iou_threshold": iou_thresh,
        "tp": tp_total,
        "fp": fp_total,
        "fn": fn_total,
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "size_stratified_recall": size_recall,
        "median_latency_ms": round(float(np.median(latencies_ms)), 2) if latencies_ms else 0.0,
        "representative_tp": rep_tp,
        "representative_fp": rep_fp,
        "representative_fn": rep_fn,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Final held-out test evaluation & baseline comparison")
    parser.add_argument("--weights", type=Path, required=True, help="New trained checkpoint (.pt)")
    parser.add_argument("--baseline-weights", type=Path, default=Path("models/tractor/best.pt"))
    parser.add_argument("--baseline-tractor-class-id", type=int, default=1)
    parser.add_argument("--dataset-dir", type=Path, default=Path("artifacts/tractor_dataset"))
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()

    # Standard Ultralytics mAP@0.5 and mAP@0.5:0.95 on untouched test split
    new_model = YOLO(str(args.weights))
    ul_test = new_model.val(data=str((args.dataset_dir / "dataset.yaml").resolve()), split="test", imgsz=args.imgsz, workers=0, plots=False)

    report = {
        "new_model_ultralytics_test": {
            "precision": round(float(ul_test.box.mp), 4),
            "recall": round(float(ul_test.box.mr), 4),
            "map50": round(float(ul_test.box.map50), 4),
            "map50_95": round(float(ul_test.box.map), 4),
            "speed_ms": {k: round(float(v), 3) for k, v in ul_test.speed.items()},
        },
        "new_model_detailed_test": evaluate_model_on_test(args.weights, 0, args.dataset_dir, imgsz=args.imgsz),
    }

    if args.baseline_weights.is_file():
        report["baseline_model_detailed_test"] = evaluate_model_on_test(
            args.baseline_weights, args.baseline_tractor_class_id, args.dataset_dir, imgsz=args.imgsz
        )

    text = json.dumps(report, indent=2)
    print(text)
    if args.out_json:
        args.out_json.write_text(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
