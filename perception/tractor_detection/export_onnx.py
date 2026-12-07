"""Export trained PyTorch YOLO checkpoint to ONNX and verify numerical & detection parity
against PyTorch and Android-identical letterbox/NMS preprocessing."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
import onnx
import onnxruntime as ort
from ultralytics import YOLO


def letterbox_android_exact(bgr: np.ndarray, size: int = 640) -> Tuple[np.ndarray, float, float, float]:
    """Exact replica of Android OnnxTractorDetector letterbox preprocessing."""
    h, w = bgr.shape[:2]
    scale = min(size / w, size / h)
    new_w = max(1, round(w * scale))
    new_h = max(1, round(h * scale))
    pad_x = (size - new_w) / 2.0
    pad_y = (size - new_h) / 2.0

    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    x0, y0 = int(round(pad_x)), int(round(pad_y))
    canvas[y0 : y0 + new_h, x0 : x0 + new_w] = resized

    chw = canvas.astype(np.float32).transpose(2, 0, 1) / 255.0
    return chw[None, ...], scale, pad_x, pad_y


def decode_android_exact(
    output: np.ndarray,
    orig_w: int,
    orig_h: int,
    scale: float,
    pad_x: float,
    pad_y: float,
    conf_thresh: float = 0.25,
    iou_thresh: float = 0.45,
) -> List[dict]:
    """Exact replica of Android YoloDecoder.decode()."""
    # output shape: [1, 4+C, N] or [1, N, 4+C]
    arr = output[0]
    if arr.shape[0] < arr.shape[1]:
        channels, num_boxes = arr.shape
        transposed = False
    else:
        num_boxes, channels = arr.shape
        transposed = True
    num_classes = channels - 4
    cands = []
    for i in range(num_boxes):
        row = arr[i, :] if transposed else arr[:, i]
        cx, cy, bw, bh = float(row[0]), float(row[1]), float(row[2]), float(row[3])
        cls_scores = row[4 : 4 + num_classes]
        cls_id = int(np.argmax(cls_scores))
        conf = float(cls_scores[cls_id])
        if conf < conf_thresh:
            continue
        x1 = max(0.0, min(float(orig_w), (cx - bw / 2.0 - pad_x) / scale))
        y1 = max(0.0, min(float(orig_h), (cy - bh / 2.0 - pad_y) / scale))
        x2 = max(0.0, min(float(orig_w), (cx + bw / 2.0 - pad_x) / scale))
        y2 = max(0.0, min(float(orig_h), (cy + bh / 2.0 - pad_y) / scale))
        if x2 > x1 and y2 > y1:
            cands.append({"class_id": cls_id, "conf": conf, "box": [x1, y1, x2, y2]})
    cands.sort(key=lambda d: d["conf"], reverse=True)
    kept = []
    for c in cands:
        keep = True
        for k in kept:
            if c["class_id"] != k["class_id"]:
                continue
            ix1 = max(c["box"][0], k["box"][0])
            iy1 = max(c["box"][1], k["box"][1])
            ix2 = min(c["box"][2], k["box"][2])
            iy2 = min(c["box"][3], k["box"][3])
            inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
            a1 = (c["box"][2] - c["box"][0]) * (c["box"][3] - c["box"][1])
            a2 = (k["box"][2] - k["box"][0]) * (k["box"][3] - k["box"][1])
            if inter / max(1e-9, a1 + a2 - inter) >= iou_thresh:
                keep = False
                break
        if keep:
            kept.append(c)
    return kept


def main() -> int:
    parser = argparse.ArgumentParser(description="Export YOLO checkpoint to ONNX and verify parity")
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output-onnx", type=Path, required=True)
    parser.add_argument("--verify-images-dir", type=Path, default=Path("artifacts/tractor_dataset/images/test"))
    parser.add_argument("--num-verify", type=int, default=12)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--opset", type=int, default=12)
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()

    model = YOLO(str(args.weights))
    exported = Path(model.export(format="onnx", imgsz=args.imgsz, opset=args.opset, dynamic=False, simplify=False))
    args.output_onnx.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(exported, args.output_onnx)

    onnx_model = onnx.load(str(args.output_onnx))
    onnx.checker.check_model(onnx_model)

    sess = ort.InferenceSession(str(args.output_onnx), providers=["CPUExecutionProvider"])
    in_meta = sess.get_inputs()[0]
    out_meta = sess.get_outputs()[0]

    # Raw tensor parity on a synthetic deterministic input
    rng = np.random.default_rng(42)
    dummy = rng.random((1, 3, args.imgsz, args.imgsz), dtype=np.float32)
    import torch
    model.model.eval()
    with torch.no_grad():
        pt_out = model.model(torch.from_numpy(dummy))[0].cpu().numpy()
    ort_out = sess.run(None, {in_meta.name: dummy})[0]
    max_abs_diff = float(np.max(np.abs(pt_out - ort_out)))
    mean_abs_diff = float(np.mean(np.abs(pt_out - ort_out)))

    # End-to-end detection parity on representative test images
    test_imgs = sorted(args.verify_images_dir.glob("*.jpg"))[: args.num_verify]
    comparisons = []
    cpu_latencies_ms = []
    for img_path in test_imgs:
        bgr = cv2.imread(str(img_path))
        h, w = bgr.shape[:2]
        tensor, scale, pad_x, pad_y = letterbox_android_exact(bgr, args.imgsz)
        t0 = time.perf_counter()
        raw = sess.run(None, {in_meta.name: tensor})[0]
        cpu_latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        ort_dets = decode_android_exact(raw, w, h, scale, pad_x, pad_y)

        pt_res = model.predict(source=str(img_path), imgsz=args.imgsz, conf=0.25, iou=0.45, verbose=False)[0]
        pt_dets = []
        if pt_res.boxes is not None:
            for box, conf, cls in zip(pt_res.boxes.xyxy.cpu().numpy(), pt_res.boxes.conf.cpu().numpy(), pt_res.boxes.cls.cpu().numpy()):
                pt_dets.append({"class_id": int(cls), "conf": float(conf), "box": [float(v) for v in box]})

        top_conf_diff = None
        top_iou = None
        if ort_dets and pt_dets:
            top_conf_diff = round(abs(ort_dets[0]["conf"] - pt_dets[0]["conf"]), 4)
            a, b = ort_dets[0]["box"], pt_dets[0]["box"]
            ix1, iy1, ix2, iy2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
            inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
            union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
            top_iou = round(inter / max(1e-9, union), 4)
        comparisons.append({
            "image": img_path.name,
            "pt_count": len(pt_dets),
            "ort_count": len(ort_dets),
            "pt_top_conf": round(pt_dets[0]["conf"], 4) if pt_dets else None,
            "ort_top_conf": round(ort_dets[0]["conf"], 4) if ort_dets else None,
            "top_conf_diff": top_conf_diff,
            "top_box_iou": top_iou,
        })

    report = {
        "onnx_path": str(args.output_onnx),
        "onnx_bytes": args.output_onnx.stat().st_size,
        "opset": args.opset,
        "input_name": in_meta.name,
        "input_shape": in_meta.shape,
        "output_name": out_meta.name,
        "output_shape": out_meta.shape,
        "raw_tensor_max_abs_diff": max_abs_diff,
        "raw_tensor_mean_abs_diff": mean_abs_diff,
        "cpu_ort_median_ms": round(float(np.median(cpu_latencies_ms)), 2) if cpu_latencies_ms else 0.0,
        "image_comparisons": comparisons,
    }
    text = json.dumps(report, indent=2)
    print(text)
    if args.out_json:
        args.out_json.write_text(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
