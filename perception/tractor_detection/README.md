# AgroADAS Tractor Detector Training & Export Pipeline

Reproducible single-class (`0: tractor`) object-detection pipeline replacing the initial ~100-image `models/tractor/best.pt` checkpoint.

## Directory Layout

- `Dockerfile`: Isolated training image inheriting `agroadas-dev:cuda12.8-ubuntu24.04` (CUDA 12.8 / RTX 5080 `sm_120`, PyTorch 2.7.1, Ultralytics 8.3.107, ONNX 1.17.0, Albumentations 2.0.5, ImageHash 4.3.2).
- `config/dataset_sources.yaml`: Dataset sources, licenses, annotation policy, and deduplication/split parameters.
- `config/train_config.yaml`: YOLO11n architecture, hyperparameters, augmentation pipeline, and ONNX export settings.
- `prepare_dataset.py`: Downloads, filters, deduplicates (`dHash`), and splits (80/10/10 grouped by author/source) Open Images V6/V7 + LVIS v1.0 tractor images and hard negatives. Writes full attribution to `manifest.json`.
- `validate_dataset.py`: Verifies image integrity, YOLO label ranges, class IDs, box-size distribution, and zero cross-split near-duplicate leakage.
- `train.py`: Deterministic YOLO11n training on GPU inside Docker.
- `evaluate.py`: Validation-split evaluation for checkpoint selection.
- `test_eval.py`: Final held-out test-set evaluation, size-stratified recall, failure-case inspection, and head-to-head comparison vs `models/tractor/best.pt`.
- `export_onnx.py`: Exports `best.pt` to static 640×640 ONNX (opset 12) and verifies numerical + detection parity against PyTorch using exact Android letterbox/NMS logic.

## Reproduction Commands

All commands run inside Docker without modifying host packages:

```bash
# 1. Build isolated training container (pass proxy args if behind corporate proxy)
docker build --network=host -f perception/tractor_detection/Dockerfile -t agroadas-tractor-train:cuda12.8 .

# 2. Prepare dataset (~2,000 positive tractor images + ~200 hard negatives)
docker run --rm --network=host -v "$PWD":/workspace -w /workspace \
  agroadas-tractor-train:cuda12.8 \
  /opt/agroadas-venv/bin/python perception/tractor_detection/prepare_dataset.py \
    --output-dir artifacts/tractor_dataset --cache-dir artifacts/tractor_dataset_cache

# 3. Validate annotations and check for split leakage
docker run --rm -v "$PWD":/workspace -w /workspace \
  agroadas-tractor-train:cuda12.8 \
  /opt/agroadas-venv/bin/python perception/tractor_detection/validate_dataset.py \
    --dataset-dir artifacts/tractor_dataset --out-json artifacts/tractor_dataset/validation_report.json

# 4. Train YOLO11n on GPU
docker run --rm --gpus all --shm-size=8g --network=host -v "$PWD":/workspace -w /workspace \
  agroadas-tractor-train:cuda12.8 \
  /opt/agroadas-venv/bin/python perception/tractor_detection/train.py \
    --dataset-yaml artifacts/tractor_dataset/dataset.yaml \
    --output-dir artifacts/tractor_training --run-name yolo11n_tractor_v1

# 5. Evaluate on validation split
docker run --rm --gpus all -v "$PWD":/workspace -w /workspace \
  agroadas-tractor-train:cuda12.8 \
  /opt/agroadas-venv/bin/python perception/tractor_detection/evaluate.py \
    --weights artifacts/tractor_training/yolo11n_tractor_v1/weights/best.pt \
    --out-json artifacts/tractor_training/yolo11n_tractor_v1/val_report.json

# 6. Final held-out test evaluation & comparison vs baseline models/tractor/best.pt
docker run --rm --gpus all -v "$PWD":/workspace -w /workspace \
  agroadas-tractor-train:cuda12.8 \
  /opt/agroadas-venv/bin/python perception/tractor_detection/test_eval.py \
    --weights artifacts/tractor_training/yolo11n_tractor_v1/weights/best.pt \
    --baseline-weights models/tractor/best.pt \
    --out-json artifacts/tractor_training/yolo11n_tractor_v1/test_report.json

# 7. Export ONNX and verify PyTorch vs ONNX Runtime parity
docker run --rm -v "$PWD":/workspace -w /workspace \
  agroadas-tractor-train:cuda12.8 \
  /opt/agroadas-venv/bin/python perception/tractor_detection/export_onnx.py \
    --weights artifacts/tractor_training/yolo11n_tractor_v1/weights/best.pt \
    --output-onnx android/app/src/main/assets/models/tractor_detector.onnx \
    --out-json artifacts/tractor_training/yolo11n_tractor_v1/onnx_parity_report.json
```

Datasets and training runs live under `artifacts/` (gitignored) and are not committed to Git.
