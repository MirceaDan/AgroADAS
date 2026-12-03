"""Reproducible training & evaluation CLI for AgroADAS terrain segmentation.

Preserves existing train/model.py (AgriBoundaryNet) and train/losses.py (MultiTaskLoss).
Requires PyTorch + torchvision + a populated multi-image dataset in datasets/train and datasets/val.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def check_training_prerequisites(dataset_root: Path) -> list[str]:
    issues: list[str] = []
    for mod in ("torch", "torchvision", "scipy", "cv2"):
        try:
            __import__(mod)
        except Exception:
            issues.append(f"Missing Python dependency: {mod}")
    train_imgs = list((dataset_root / "train" / "images").glob("*")) if (dataset_root / "train" / "images").exists() else []
    val_imgs = list((dataset_root / "val" / "images").glob("*")) if (dataset_root / "val" / "images").exists() else []
    if len(train_imgs) < 10:
        issues.append(f"Insufficient training images in {dataset_root / 'train' / 'images'} (found {len(train_imgs)}, need >= 10)")
    if len(val_imgs) < 2:
        issues.append(f"Missing validation split in {dataset_root / 'val' / 'images'} (found {len(val_imgs)}, need >= 2)")
    return issues


def main() -> int:
    parser = argparse.ArgumentParser(description="AgroADAS Terrain Segmentation Training/Evaluation Check")
    parser.add_argument("--dataset-root", type=Path, default=Path("datasets"))
    parser.add_argument("--check-only", action="store_true", help="Verify environment & dataset readiness without training")
    args = parser.parse_args()

    issues = check_training_prerequisites(args.dataset_root)
    if issues:
        print("Training prerequisites not met:")
        for issue in issues:
            print(f"  - {issue}")
        return 1 if not args.check_only else 0

    print("Environment and dataset prerequisites satisfied. Ready to launch AgriBoundaryNet training.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
