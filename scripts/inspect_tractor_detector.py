#!/usr/bin/env python3
"""Inspect and smoke-test the candidate tractor detector (models/tractor/best.pt).

Run inside the AgroADAS Docker image. Ultralytics is not part of the image, so install it
into a throw-away directory and pass it via --ultralytics-path, e.g.:

    pip install --no-deps --target /tmp/ul ultralytics
    python3 scripts/inspect_tractor_detector.py --ultralytics-path /tmp/ul IMG [IMG ...]

Prints checkpoint metadata, class names, output tensor shape and detections per image.
Optionally exports ONNX and compares it with the PyTorch model (--export-onnx).
"""
import argparse
import sys


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("images", nargs="*")
    ap.add_argument("--weights", default="models/tractor/best.pt")
    ap.add_argument("--ultralytics-path", default=None)
    ap.add_argument("--conf", type=float, default=0.10)
    ap.add_argument("--export-onnx", default=None, help="output .onnx path")
    ap.add_argument("--save-dir", default=None)
    args = ap.parse_args()
    if args.ultralytics_path:
        sys.path.insert(0, args.ultralytics_path)

    import numpy as np
    import torch
    from ultralytics import YOLO

    ck = torch.load(args.weights, map_location="cpu", weights_only=False)
    ta = ck.get("train_args", {})
    print("ultralytics version :", ck.get("version"))
    print("license             :", ck.get("license"))
    print("base model          :", ta.get("model"))
    print("dataset             :", ta.get("data"))
    print("imgsz / epochs      :", ta.get("imgsz"), "/", ta.get("epochs"))
    print("augment fliplr/mosaic:", ta.get("fliplr"), ta.get("mosaic"))
    model = YOLO(args.weights)
    print("task                :", model.task)
    print("class names         :", model.names)

    with torch.no_grad():
        out = model.model.eval()(torch.zeros(1, 3, 640, 640))
    raw = out[0] if isinstance(out, (list, tuple)) else out
    print("raw output shape    :", tuple(raw.shape), "(1, 4+nc, anchors): cx,cy,w,h in input pixels, then class scores")

    for path in args.images:
        res = model.predict(path, conf=args.conf, imgsz=640, verbose=False, device="cpu")[0]
        h, w = res.orig_shape
        print(f"\n{path}  ({w}x{h})")
        if len(res.boxes) == 0:
            print("  no detections")
        for b in res.boxes:
            x1, y1, x2, y2 = [float(v) for v in b.xyxy[0]]
            print(f"  cls={int(b.cls)}({model.names[int(b.cls)]}) conf={float(b.conf):.3f} "
                  f"xyxy=({x1:.0f},{y1:.0f},{x2:.0f},{y2:.0f})  bottom_edge_y/H={y2 / h:.2f}")
        if args.save_dir:
            import os
            import cv2
            os.makedirs(args.save_dir, exist_ok=True)
            cv2.imwrite(os.path.join(args.save_dir, os.path.basename(path) + ".det.jpg"), res.plot())

    if args.export_onnx:
        p = model.export(format="onnx", imgsz=640, opset=12, simplify=False)
        import onnxruntime as ort
        sess = ort.InferenceSession(p, providers=["CPUExecutionProvider"])
        x = np.random.RandomState(0).rand(1, 3, 640, 640).astype("float32")
        o_onnx = sess.run(None, {sess.get_inputs()[0].name: x})[0]
        with torch.no_grad():
            o = model.model.eval()(torch.from_numpy(x))
        o = (o[0] if isinstance(o, (list, tuple)) else o).numpy()
        print("\nONNX file:", p)
        print("ONNX output shape:", o_onnx.shape, " max|diff| vs torch:", float(np.abs(o_onnx - o).max()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
