"""Validate annotations, image integrity, split leakage, and compute dataset statistics."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List

import imagehash
from PIL import Image


def validate_dataset(dataset_dir: Path, max_cross_split_hamming: int = 4) -> dict:
    errors: List[str] = []
    split_stats: Dict[str, dict] = {}
    hashes_by_split: Dict[str, List[tuple]] = {}
    widths, heights = [], []
    area_buckets = Counter()

    for split in ("train", "val", "test"):
        img_dir = dataset_dir / "images" / split
        lbl_dir = dataset_dir / "labels" / split
        if not img_dir.is_dir() or not lbl_dir.is_dir():
            errors.append(f"Missing directory for split '{split}'")
            continue
        imgs = sorted(img_dir.glob("*.jpg")) + sorted(img_dir.glob("*.png"))
        n_pos = 0
        n_neg = 0
        n_boxes = 0
        hashes_by_split[split] = []

        for img_path in imgs:
            try:
                with Image.open(img_path) as im:
                    im.verify()
                with Image.open(img_path) as im:
                    w, h = im.size
                    widths.append(w)
                    heights.append(h)
                    hashes_by_split[split].append((img_path.name, imagehash.dhash(im.convert("RGB"))))
            except Exception as exc:
                errors.append(f"Corrupt image {img_path}: {exc}")
                continue

            lbl_path = lbl_dir / f"{img_path.stem}.txt"
            if not lbl_path.is_file():
                errors.append(f"Missing label file for {img_path.name}")
                continue
            lines = [ln.strip() for ln in lbl_path.read_text().splitlines() if ln.strip()]
            if not lines:
                n_neg += 1
                continue
            n_pos += 1
            for line_no, ln in enumerate(lines, 1):
                parts = ln.split()
                if len(parts) != 5:
                    errors.append(f"Bad YOLO format {lbl_path.name}:{line_no}")
                    continue
                cls_id = int(parts[0])
                cx, cy, bw, bh = map(float, parts[1:])
                if cls_id != 0:
                    errors.append(f"Unexpected class id {cls_id} in {lbl_path.name}:{line_no} (expected 0)")
                if not (0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0 and 0.0 < bw <= 1.0 and 0.0 < bh <= 1.0):
                    errors.append(f"Out-of-range box in {lbl_path.name}:{line_no}: {parts}")
                n_boxes += 1
                area = bw * bh
                if area < 0.04:
                    area_buckets["small (<4% frame)"] += 1
                elif area < 0.25:
                    area_buckets["medium (4-25% frame)"] += 1
                else:
                    area_buckets["large (>=25% frame)"] += 1

        split_stats[split] = {
            "images": len(imgs),
            "positives": n_pos,
            "negatives": n_neg,
            "boxes": n_boxes,
            "boxes_per_positive": round(n_boxes / max(1, n_pos), 3),
        }

    # Check train vs val/test leakage via dHash
    leakage_pairs = 0
    train_hashes = hashes_by_split.get("train", [])
    for other in ("val", "test"):
        for oname, oh in hashes_by_split.get(other, []):
            for tname, th in train_hashes:
                if (oh - th) <= max_cross_split_hamming:
                    leakage_pairs += 1
                    break

    report = {
        "valid": len(errors) == 0 and leakage_pairs == 0,
        "error_count": len(errors),
        "errors_sample": errors[:20],
        "cross_split_near_duplicates": leakage_pairs,
        "splits": split_stats,
        "total_images": sum(s["images"] for s in split_stats.values()),
        "total_boxes": sum(s["boxes"] for s in split_stats.values()),
        "box_size_distribution": dict(area_buckets),
        "resolution": {
            "min_w": min(widths) if widths else 0,
            "max_w": max(widths) if widths else 0,
            "median_w": sorted(widths)[len(widths) // 2] if widths else 0,
            "min_h": min(heights) if heights else 0,
            "max_h": max(heights) if heights else 0,
            "median_h": sorted(heights)[len(heights) // 2] if heights else 0,
        },
    }
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate AgroADAS tractor dataset")
    parser.add_argument("--dataset-dir", type=Path, default=Path("artifacts/tractor_dataset"))
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()

    report = validate_dataset(args.dataset_dir)
    text = json.dumps(report, indent=2)
    print(text)
    if args.out_json:
        args.out_json.write_text(text)
    return 0 if report["valid"] else 1


if __name__ == "__main__":
    sys.exit(main())
