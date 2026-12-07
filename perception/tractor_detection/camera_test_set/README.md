# Repeatable Camera Test Set (Indoor Screen/Print + Outdoor)

This directory defines a repeatable evaluation set and offline scoring harness for validating the AgroADAS Android tractor detector (`tractor_detector.onnx`) with a smartphone camera.

> **Important scope note:** Photographs of printed tractor images or tractor images displayed on a monitor/TV are useful for verifying the Android camera capture, rotation, preprocessing, ONNX Runtime execution, and UI overlay pipeline. **They are NOT proof of detection or geolocation accuracy on real tractors outdoors.**

## Required Test Categories

Capture at least 2–3 smartphone photos per category and record each image in `manifest.csv` (copy from `manifest_template.csv`):

| Category | Description | Purpose |
|---|---|---|
| `printed_close` | Printed tractor photo on matte/plain paper, ~0.4–0.8 m, straight-on | Baseline pipeline sanity check |
| `printed_angled` | Printed tractor photo at ~30–45° oblique angle, ~0.8–1.5 m | Perspective / foreshortening check |
| `screen_close` | Tractor photo displayed on laptop/monitor, ~0.4–0.8 m, normal indoor lighting | Screen-capture moiré / glare tolerance |
| `screen_far_dim` | Tractor photo on screen at ~1.2–2.0 m or dim/warm indoor lighting | Small-box & low-light behavior |
| `negative_indoor` | Desk, wall, empty monitor, toy/non-tractor vehicle, printed non-tractor | False-positive check |
| `outdoor_real` | Genuine outdoor photographs of real tractors (various distances, orientations, partial occlusion) | Real-world domain check (required before field use) |

## Recommended Source Images for Printing / Screen Display

To avoid test-set leakage, prefer held-out test images from `artifacts/tractor_dataset/images/test/` (e.g., `oi_test_835f2b52804f193a.jpg`, `oi_test_8b995c1d8bd75bc0.jpg`, `lvis_train_000000095611.jpg`, `lvis_train_000000368293.jpg`) or fresh Creative Commons tractor photographs not in `artifacts/tractor_dataset/images/train/`.

## Running Offline ONNX Parity on Captured Phone Photos

Place captured photos in `artifacts/camera_test_set/images/` and populate `artifacts/camera_test_set/manifest.csv`, then run:

```bash
docker run --rm -v "$PWD":/workspace -w /workspace agroadas-tractor-train:cuda12.8 \
  /opt/agroadas-venv/bin/python perception/tractor_detection/camera_test_set/run_camera_eval.py \
  --manifest artifacts/camera_test_set/manifest.csv \
  --onnx android/app/src/main/assets/models/tractor_detector.onnx
```

This runs the exact Android preprocessing (`640x640` square letterbox, RGB `[0,1]`, NCHW) and NMS decoding (`conf=0.25`, `iou=0.45`) with EXIF upright orientation handling, printing per-category detection rate, confidence, and latency so you can compare desktop ONNX Runtime results directly against on-device Android logs.
