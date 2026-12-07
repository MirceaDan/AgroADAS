"""Train the AgroADAS single-class tractor detector (YOLO11n) inside Docker."""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import torch
import ultralytics
import yaml
from ultralytics import YOLO


def main() -> int:
    parser = argparse.ArgumentParser(description="Train AgroADAS tractor detector")
    parser.add_argument("--config", type=Path, default=Path("perception/tractor_detection/config/train_config.yaml"))
    parser.add_argument("--dataset-yaml", type=Path, default=Path("artifacts/tractor_dataset/dataset.yaml"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/tractor_training"))
    parser.add_argument("--run-name", type=str, default="yolo11n_tractor_v1")
    parser.add_argument("--epochs", type=int, default=None, help="Optional override of config epochs")
    parser.add_argument("--batch", type=int, default=None, help="Optional override of config batch size")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    model_cfg = cfg["model"]
    tr = cfg["training"]
    aug = cfg["augmentations"]

    epochs = args.epochs if args.epochs is not None else tr["epochs"]
    batch = args.batch if args.batch is not None else tr["batch"]

    device = tr["device"] if torch.cuda.is_available() else "cpu"
    print(f"[Train] PyTorch {torch.__version__}, Ultralytics {ultralytics.__version__}, device={device}")
    if torch.cuda.is_available():
        print(f"[Train] GPU: {torch.cuda.get_device_name(0)}")

    model = YOLO(model_cfg["initial_weights"])
    t0 = time.time()
    results = model.train(
        data=str(args.dataset_yaml.resolve()),
        epochs=epochs,
        patience=tr["patience"],
        imgsz=model_cfg["imgsz"],
        batch=batch,
        workers=tr["workers"],
        device=device,
        seed=tr["seed"],
        deterministic=tr["deterministic"],
        optimizer=tr["optimizer"],
        lr0=tr["lr0"],
        lrf=tr["lrf"],
        momentum=tr["momentum"],
        weight_decay=tr["weight_decay"],
        warmup_epochs=tr["warmup_epochs"],
        cos_lr=tr["cos_lr"],
        close_mosaic=tr["close_mosaic"],
        amp=tr["amp"],
        project=str(args.output_dir.resolve()),
        name=args.run_name,
        exist_ok=True,
        # Augmentations (train split only; Ultralytics does not augment val/test)
        hsv_h=aug["hsv_h"],
        hsv_s=aug["hsv_s"],
        hsv_v=aug["hsv_v"],
        degrees=aug["degrees"],
        translate=aug["translate"],
        scale=aug["scale"],
        shear=aug["shear"],
        perspective=aug["perspective"],
        flipud=aug["flipud"],
        fliplr=aug["fliplr"],
        mosaic=aug["mosaic"],
        mixup=aug["mixup"],
        erasing=aug["erasing"],
    )
    elapsed_sec = time.time() - t0

    run_dir = Path(results.save_dir)
    best_pt = run_dir / "weights" / "best.pt"
    summary = {
        "architecture": model_cfg["architecture"],
        "initial_weights": model_cfg["initial_weights"],
        "imgsz": model_cfg["imgsz"],
        "seed": tr["seed"],
        "epochs_configured": epochs,
        "batch": batch,
        "training_duration_sec": round(elapsed_sec, 2),
        "best_weights": str(best_pt),
        "best_weights_bytes": best_pt.stat().st_size if best_pt.is_file() else 0,
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "ultralytics": ultralytics.__version__,
            "cuda_available": torch.cuda.is_available(),
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        },
        "val_metrics": {
            "precision": float(results.results_dict.get("metrics/precision(B)", 0.0)),
            "recall": float(results.results_dict.get("metrics/recall(B)", 0.0)),
            "map50": float(results.results_dict.get("metrics/mAP50(B)", 0.0)),
            "map50_95": float(results.results_dict.get("metrics/mAP50-95(B)", 0.0)),
        },
    }
    (run_dir / "training_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
