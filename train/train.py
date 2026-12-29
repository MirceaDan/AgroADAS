"""AgroADAS SBCWL Training Script.

Runs dataset validation, leak-free session-grouped train/val splitting,
multi-task SBCWL training, per-component loss & geometric metric logging,
checkpointing, and qualitative overlay generation into a dedicated experiment
directory.
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np
import torch
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader

try:
    from . import config
    from .annotations import (
        IMAGE_EXTENSIONS,
        load_sample_annotations,
        rasterize_polygons,
        resample_waypoints,
        validate_dataset,
    )
    from .dataset import AgroADASDataset, deduplicate_samples_by_md5, split_by_session
    from .evaluate import compute_waypoint_metrics, evaluate
    from .inference import predict_rgb, save_comparison_overlay
    from .losses import MultiTaskLoss
    from .model import AgroADAS
    from .transforms import build_train_transforms, build_val_transforms
    from .utils import plot_losses, print_model_summary, save_checkpoint, set_seed
except ImportError:
    import config
    from annotations import (
        IMAGE_EXTENSIONS,
        load_sample_annotations,
        rasterize_polygons,
        resample_waypoints,
        validate_dataset,
    )
    from dataset import AgroADASDataset, deduplicate_samples_by_md5, split_by_session
    from evaluate import compute_waypoint_metrics, evaluate
    from inference import predict_rgb, save_comparison_overlay
    from losses import MultiTaskLoss
    from model import AgroADAS
    from transforms import build_train_transforms, build_val_transforms
    from utils import plot_losses, print_model_summary, save_checkpoint, set_seed


def resolve_device(requested: str = "auto") -> torch.device:
    if requested == "cpu":
        return torch.device("cpu")
    if requested in ("cuda", "auto") and torch.cuda.is_available():
        try:
            _ = torch.zeros(1, device="cuda") + 1.0
            return torch.device("cuda")
        except Exception:
            if requested == "cuda":
                raise
    return torch.device("cpu")


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train AgroADAS SBCWL multi-task model.")
    parser.add_argument("--dataset-dir", type=Path, default=config.TRAIN_DIR)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=config.EPOCHS)
    parser.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=config.LEARNING_RATE)
    parser.add_argument("--weight-decay", type=float, default=config.WEIGHT_DECAY)
    parser.add_argument("--width", type=int, default=config.IMAGE_WIDTH)
    parser.add_argument("--height", type=int, default=config.IMAGE_HEIGHT)
    parser.add_argument("--num-waypoints", type=int, default=config.NUM_WAYPOINTS)
    parser.add_argument("--lambda-seg", type=float, default=config.LAMBDA_SEG)
    parser.add_argument("--lambda-wp", type=float, default=config.LAMBDA_WP)
    parser.add_argument("--lambda-bc", type=float, default=config.LAMBDA_BC)
    parser.add_argument("--seed", type=int, default=config.SEED)
    parser.add_argument("--device", type=str, default=config.DEVICE, choices=("auto", "cpu", "cuda"))
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--keep-duplicates", action="store_true", help="Keep byte-identical duplicate images")
    parser.add_argument(
        "--val-sessions",
        type=str,
        nargs="*",
        default=None,
        help="Explicit session IDs to hold out for validation",
    )
    return parser.parse_args(argv)


def run_training(args: argparse.Namespace) -> Dict:
    t0 = time.time()
    set_seed(args.seed)
    device = resolve_device(args.device)

    if args.output_dir is None:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_dir = config.EXPERIMENTS_DIR / f"sbcwl_run_{stamp}"
    else:
        out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Dataset validation
    validation_report = validate_dataset(args.dataset_dir)
    (out_dir / "dataset_validation.json").write_text(
        json.dumps(validation_report, indent=2), encoding="utf-8"
    )

    # 2. Load samples & optionally deduplicate byte-identical images
    image_dir = args.dataset_dir / "images"
    mask_dir = args.dataset_dir / "masks"
    wp_dir = args.dataset_dir / "waypoints"
    image_paths = sorted(
        p for p in image_dir.glob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    all_samples = [load_sample_annotations(p, mask_dir, wp_dir) for p in image_paths]

    dropped_duplicates: List[str] = []
    if not args.keep_duplicates:
        usable_samples, dropped_duplicates = deduplicate_samples_by_md5(all_samples)
    else:
        usable_samples = all_samples

    train_samples, val_samples = split_by_session(
        usable_samples,
        val_sessions=args.val_sessions,
    )

    split_info = {
        "total_images_on_disk": len(all_samples),
        "deduplicated_images": len(usable_samples),
        "dropped_duplicates": dropped_duplicates,
        "train_count": len(train_samples),
        "val_count": len(val_samples),
        "train_sessions": sorted({s.session_id for s in train_samples}),
        "val_sessions": sorted({s.session_id for s in val_samples}),
        "train_files": [s.image_path.name for s in train_samples],
        "val_files": [s.image_path.name for s in val_samples],
    }
    (out_dir / "split.json").write_text(json.dumps(split_info, indent=2), encoding="utf-8")

    # 3. Datasets & DataLoaders
    train_dataset = AgroADASDataset(
        args.dataset_dir,
        transforms=build_train_transforms(args.width, args.height),
        num_waypoints=args.num_waypoints,
        samples=train_samples,
        mask_size=(args.width, args.height),
    )
    val_dataset = AgroADASDataset(
        args.dataset_dir,
        transforms=build_val_transforms(args.width, args.height),
        num_waypoints=args.num_waypoints,
        samples=val_samples,
        mask_size=(args.width, args.height),
    )

    gen = torch.Generator()
    gen.manual_seed(args.seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=min(args.batch_size, len(train_dataset)),
        shuffle=True,
        num_workers=0,
        generator=gen,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=min(args.batch_size, len(val_dataset)),
        shuffle=False,
        num_workers=0,
    )

    # 4. Model, Loss, Optimizer
    model = AgroADAS(
        num_classes=config.NUM_CLASSES,
        num_waypoints=args.num_waypoints,
        pretrained=not args.no_pretrained,
    ).to(device)
    print(f"Using device: {device}")
    print_model_summary(model)

    criterion = MultiTaskLoss(
        lambda_seg=args.lambda_seg,
        lambda_wp=args.lambda_wp,
        lambda_bc=args.lambda_bc,
        use_offset_bc=True,
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=8)

    run_config = {
        "dataset_dir": str(args.dataset_dir),
        "output_dir": str(out_dir),
        "device": str(device),
        "seed": args.seed,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "image_width": args.width,
        "image_height": args.height,
        "num_classes": config.NUM_CLASSES,
        "class_names": list(config.CLASS_NAMES),
        "num_waypoints": args.num_waypoints,
        "lambda_seg": args.lambda_seg,
        "lambda_wp": args.lambda_wp,
        "lambda_bc": args.lambda_bc,
        "pretrained_backbone": not args.no_pretrained,
        "keep_duplicates": args.keep_duplicates,
        "use_offset_bc": True,
    }
    (out_dir / "config.json").write_text(json.dumps(run_config, indent=2), encoding="utf-8")

    # 5. Training Loop
    best_val_loss = float("inf")
    best_epoch = -1
    best_val_metrics: Dict[str, float] = {}
    train_history: List[Dict[str, float]] = []
    val_history: List[Dict[str, float]] = []

    best_ckpt_path = out_dir / "best_model.pth"
    last_ckpt_path = out_dir / "last_model.pth"

    for epoch in range(1, args.epochs + 1):
        model.train()
        tr_sums = {"total": 0.0, "seg": 0.0, "dice": 0.0, "ce": 0.0, "wp": 0.0, "bc": 0.0}
        n_batches = 0

        for sample in train_loader:
            images = sample["image"].to(device)
            masks = sample["mask"].to(device)
            waypoints = sample["waypoints"].to(device)
            target_bdist = sample["target_boundary_dist"].to(device)
            has_boundary = sample["has_boundary"].to(device)

            optimizer.zero_grad()
            pred_seg, pred_wp = model(images)
            loss, comps = criterion(
                pred_seg,
                masks,
                pred_wp,
                waypoints,
                target_boundary_dist=target_bdist,
                has_boundary=has_boundary,
                return_components=True,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

            for k in tr_sums:
                tr_sums[k] += comps[k]
            n_batches += 1

        tr_epoch = {k: v / max(n_batches, 1) for k, v in tr_sums.items()}
        tr_epoch["epoch"] = epoch
        tr_epoch["lr"] = float(optimizer.param_groups[0]["lr"])
        train_history.append(tr_epoch)

        val_metrics = evaluate(model, val_loader, criterion, device, num_classes=config.NUM_CLASSES)
        val_metrics["epoch"] = epoch
        val_history.append(val_metrics)
        scheduler.step(val_metrics["loss"])

        if val_metrics["loss"] < best_val_loss:
            best_val_loss = val_metrics["loss"]
            best_epoch = epoch
            best_val_metrics = dict(val_metrics)
            save_checkpoint(
                model,
                optimizer,
                epoch,
                best_val_loss,
                best_ckpt_path,
                extra={
                    "num_classes": config.NUM_CLASSES,
                    "num_waypoints": args.num_waypoints,
                    "image_width": args.width,
                    "image_height": args.height,
                    "val_metrics": best_val_metrics,
                },
            )

        if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs:
            print(
                f"Epoch {epoch:03d}/{args.epochs} | "
                f"tr_tot={tr_epoch['total']:.4f} (seg={tr_epoch['seg']:.4f}, wp={tr_epoch['wp']:.5f}, bc={tr_epoch['bc']:.5f}) | "
                f"val_tot={val_metrics['loss']:.4f} (seg={val_metrics['seg']:.4f}, wp={val_metrics['wp']:.5f}, bc={val_metrics['bc']:.5f}) | "
                f"mIoU={val_metrics['iou']:.3f} ADE={val_metrics['ade_px']:.1f}px latMAE={val_metrics['lateral_mae_px']:.1f}px"
            )

    save_checkpoint(
        model,
        optimizer,
        args.epochs,
        val_history[-1]["loss"],
        last_ckpt_path,
        extra={
            "num_classes": config.NUM_CLASSES,
            "num_waypoints": args.num_waypoints,
            "image_width": args.width,
            "image_height": args.height,
        },
    )

    # 6. Reload best checkpoint and evaluate on train + val + render qualitative overlays
    best_ckpt = torch.load(str(best_ckpt_path), map_location=device, weights_only=False)
    model.load_state_dict(best_ckpt["model_state_dict"])
    model.eval()

    train_eval_loader = DataLoader(
        AgroADASDataset(
            args.dataset_dir,
            transforms=build_val_transforms(args.width, args.height),
            num_waypoints=args.num_waypoints,
            samples=train_samples,
            mask_size=(args.width, args.height),
        ),
        batch_size=min(args.batch_size, len(train_samples)),
        shuffle=False,
        num_workers=0,
    )
    final_train_metrics = evaluate(
        model, train_eval_loader, criterion, device, num_classes=config.NUM_CLASSES
    )
    final_val_metrics = evaluate(
        model, val_loader, criterion, device, num_classes=config.NUM_CLASSES
    )

    overlays_dir = out_dir / "overlays"
    overlays_dir.mkdir(parents=True, exist_ok=True)
    per_sample_eval = []

    samples_to_render = [("val", s) for s in val_samples] + [
        ("train", s) for s in train_samples[:2]
    ] + [("train", train_samples[-1])]
    seen_stems = set()
    for split_name, meta in samples_to_render:
        if meta.stem in seen_stems:
            continue
        seen_stems.add(meta.stem)
        bgr = cv2.imread(str(meta.image_path))
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        resized_rgb, pred_mask, pred_wp = predict_rgb(
            model, rgb, device, width=args.width, height=args.height
        )
        gt_mask = rasterize_polygons(meta.polygons, width=args.width, height=args.height)
        gt_wp = (
            resample_waypoints(meta.waypoints.points_norm, args.num_waypoints)
            if meta.waypoints is not None
            else None
        )
        wm = (
            compute_waypoint_metrics(pred_wp, gt_wp, width=args.width, height=args.height)
            if gt_wp is not None
            else {}
        )
        save_comparison_overlay(
            overlays_dir / f"{split_name}_{meta.stem}.png",
            image_rgb=resized_rgb,
            pred_mask=pred_mask,
            pred_wp_norm=pred_wp,
            gt_mask=gt_mask,
            gt_wp_norm=gt_wp,
            title=f"{split_name}:{meta.stem}",
        )
        per_sample_eval.append(
            {
                "split": split_name,
                "stem": meta.stem,
                "session_id": meta.session_id,
                "pred_wp_norm": [[round(float(u), 4), round(float(v), 4)] for u, v in pred_wp],
                "gt_wp_norm": [[round(float(u), 4), round(float(v), 4)] for u, v in gt_wp] if gt_wp is not None else None,
                "metrics": wm,
            }
        )

    plot_losses(train_history, val_history, save_path=out_dir / "loss_curves.png")

    runtime_sec = round(time.time() - t0, 2)
    summary = {
        "runtime_seconds": runtime_sec,
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "best_checkpoint": str(best_ckpt_path),
        "last_checkpoint": str(last_ckpt_path),
        "split": split_info,
        "final_train_metrics_at_best_ckpt": final_train_metrics,
        "final_val_metrics_at_best_ckpt": final_val_metrics,
        "per_sample_eval": per_sample_eval,
    }
    (out_dir / "history.json").write_text(
        json.dumps({"train": train_history, "val": val_history}, indent=2), encoding="utf-8"
    )
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"\nTraining complete in {runtime_sec:.1f}s. Best epoch={best_epoch}, best val loss={best_val_loss:.4f}")
    print(f"Artifacts saved to: {out_dir}")
    return summary


def main(argv: Optional[List[str]] = None) -> None:
    args = parse_args(argv)
    run_training(args)


if __name__ == "__main__":
    main()