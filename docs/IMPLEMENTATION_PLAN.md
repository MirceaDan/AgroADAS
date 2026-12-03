# AgroADAS Autonomous Garden Robot — Implementation Plan

## 1. Phase 0 Repository Audit

### 1.1 Existing Assets Inventory

| Path | Role | Current Status |
|---|---|---|
| `train/model.py` | `AgriBoundaryNet`: ResNet-18 `SharedBackbone` + `BoundaryHead` (2-channel segmentation) + `WaypointHead` (3 image-space `(u, v)` waypoints). | Implemented, untrained (no weights checked in). |
| `train/phi.py` | Boundary-to-Waypoint Mapping Operator $\Phi: B \to W_{gt}$ (morphological gradient, 8-connected graph, ordering, arc-length sampling). | Implemented, but calls undefined `largest_component(boundary)`. |
| `train/losses.py` | `DiceLoss`, `_boundary_consistency_loss` (EDT + `grid_sample`), and `MultiTaskLoss` ($L = \lambda_{seg} L_{seg} + \lambda_{wp} L_{wp} + \lambda_{bc} L_{bc}$). | Implemented; depends on `torch` + `scipy`. |
| `train/dataset.py` | `AgroADASDataset` loading RGB images and grayscale masks, deriving waypoints online via `phi()`. | Implemented; expects identical filenames in `images/` and `masks/`. |
| `train/transforms.py` | Spatial & photometric transforms (`Resize`, `RandomHorizontalFlip`, `RandomBrightness`, `RandomContrast`, `Normalize`, `ToTensor`). | Implemented. |
| `train/train.py` | CPU training loop using `AdamW` and `ReduceLROnPlateau`. | Incomplete / broken imports & config keys (see §1.2). |
| `train/evaluate.py` | `compute_iou`, `compute_dice`, `compute_waypoint_rmse`, `evaluate()`. | Implemented. |
| `train/utils.py` | Seeding, checkpointing, `AverageMeter`, `overlay_mask` (3 classes: `background`, `unplowed`, `plowed`), plotting. | Implemented. |
| `train/config.py` | Dataset paths, image dimensions (`640x480`), hyperparameters, loss weights. | Partial; missing keys referenced by `train.py`. |
| `train/inference.py` | Python inference entry point. | Empty (0 bytes). |
| `agroadas_inference/` | C++17 Raspberry Pi inference app (`RaspiCamera` via `libcamera`, `InferenceEngine` via LibTorch TorchScript, OpenCV visualization, `Test::runStressTest`). | Implemented for Pi; requires LibTorch (`thirdparty/libtorch`), `libcamera`, `jsoncpp`, and trained `.ts`/`.pth` weights (all absent in repo). |
| `datasets/` | 1 sample image (`20231229_131009.png`), 1 mask (`20231229_131009_mask.png`), 1 waypoint JSON, and prototype photos. | Minimal sample only; `val/` and `test/` splits do not exist. |
| `scripts/capture.py` | Raspberry Pi `Picamera2` daylight dataset capture daemon with atomic JPEG writes. | Functional on Raspberry Pi with `picamera2`. |
| `SteerByWire_POC/` | Parametric FreeCAD Python scripts for a desktop pinion/sector steering demonstrator (+/-35° mechanical stops). | Concept demonstrator only. |
| `headlessSetup.txt` | Raspberry Pi setup notes (systemd service, OpenCV, LibTorch ARM build notes, QNNPACK quantized Conv2D caveat on ARM). | Reference notes. |

### 1.2 Identified Gaps, Bugs, and Compatibility Constraints

1. **Semantic class mismatch**: `train/utils.py` defines 3 terrain classes (`0 = background`, `1 = unplowed`, `2 = plowed`), while `train/config.py` (`NUM_CLASSES = 2`), `train/model.py` (`Conv2d(128, 2, 1)`), and `agroadas_inference/model/model_info.json` (`["background", "boundary"]`) use 2 classes. Both schemas must be explicitly supported and documented.
2. **Training script inconsistencies**:
   - `train/train.py` imports `AgroADAS` from `model.py`, which actually defines `AgriBoundaryNet`.
   - `train/train.py` uses `config.SEED`, `config.WEIGHT_DECAY`, and `config.NUM_EPOCHS`, none of which exist in `train/config.py` (`EPOCHS` is defined instead).
   - `train/config.py` resolves `DATASET_DIR` to `train/datasets` instead of repository-root `datasets/`.
   - `train/phi.py` calls `largest_component(boundary)`, which is not defined.
   - `datasets/train/masks/20231229_131009_mask.png` has a `_mask` suffix while `dataset.py` looks up `mask_dir / image_path.name`.
3. **Missing ML assets**: No trained weights (`.pth`, `.ts`, `.onnx`) or multi-sample datasets exist in the repository. No model accuracy can be claimed without training on real data.
4. **Target platform constraints**:
   - Initial compute target: **Raspberry Pi 5** (ARM64 CPU, optional future AI accelerator such as Hailo-8L / Coral / NPU).
   - Monocular wide-angle RGB/IR-capable camera (requires radial/tangential distortion calibration; monocular scale is inherently unobservable without wheel odometry or IMU).
   - Microcontroller handles low-level motor/actuator PWM, encoders, and hardware E-STOP independent of Linux/Android/NN inference.
5. **Development host environment** (verified during audit):
   - Available: `g++ 13.3.0` (C++17), `make`, `OpenCV 4` C++ headers/libs, Python 3.14 (`numpy`, `cv2`, `scipy`, `pytest`), OpenJDK 21.
   - Not installed on host: `cmake`, `libtorch`, `libcamera`, `torchvision`, `onnxruntime`, `gradle`, Android SDK (`ANDROID_HOME`).
   - Implication: Provide both `CMakeLists.txt` (standard Pi/Linux builds) and a top-level `Makefile` (immediate compilation & testing with `g++`/`make`). Android project must include full Gradle configuration and build instructions, and its build status must be reported honestly as unbuilt unless Gradle + Android SDK are present.

### 1.3 Preservation Policy

Existing directories (`train/`, `agroadas_inference/`, `datasets/`, `scripts/`, `SteerByWire_POC/`) are preserved in place. New perception modules in `perception/terrain_segmentation/` wrap and interoperate with the existing `train/` SBCWL architecture rather than deleting or overwriting it.

---

## 2. Proposed Modular Architecture

```
AgroADAS/
├── perception/                  # Modular neural & classical perception interfaces + training/eval
│   ├── common/                  # Shared typed outputs, frame metadata, confidence/uncertainty
│   ├── person_tracking/         # Person detector interface + persistent IoU/Kalman tracker
│   ├── hand_gesture/            # Hand gesture recognizer (FOLLOW_ACTIVATE, OPEN_PALM_STOP)
│   ├── voice_stop/              # Spoken "STOP" keyword detector (high-priority safety path)
│   ├── terrain_segmentation/    # Wraps existing train/ SBCWL (background/unplowed/plowed + lawn/snow)
│   ├── depth_estimation/        # Monocular depth interface with explicit per-pixel uncertainty
│   └── obstacle_traversability/ # Obstacle detection & traversability grid synthesis
├── mapping/                     # Wide-angle calibration, visual odometry, sparse 3D map, replay
│   ├── camera_model.py          # Pinhole + radial/tangential distortion & undistortion
│   ├── visual_odometry.py       # Feature tracking (ORB/LK), Essential matrix, relative pose
│   ├── scale_estimator.py       # Metric scale fusion from wheel odometry & IMU
│   ├── map_representation.py    # Sparse 3D landmarks, 2D occupancy/traversability, uncertainty
│   └── replay.py                # Deterministic recorded-sequence replay pipeline
├── core/                        # C++17 central application, planners, safety supervisor
│   ├── include/agroadas/        # Public headers (types, sensors, world_model, safety, planners, protocol)
│   ├── src/                     # Deterministic C++17 implementations
│   └── CMakeLists.txt
├── simulation/                  # Deterministic robot physics, synthetic sensors, replay runner, demo
├── android/                     # Standalone Android 10+ (minSdk 29) Kotlin + Gradle app
├── firmware/                    # Microcontroller binary/framed protocol & reference C++ firmware
├── tests/                       # C++ unit/safety/integration tests + Python pytest suites
├── docs/                        # Implementation plan, architecture, protocol, safety, limitations
├── train/                       # Preserved existing PyTorch SBCWL training pipeline
├── agroadas_inference/          # Preserved existing Raspberry Pi LibTorch inference app
├── scripts/                     # Preserved Raspberry Pi capture script
└── SteerByWire_POC/             # Preserved FreeCAD mechanical steering POC
```

### 2.1 Dependency Graph

```
[Camera / Wheel Odom / IMU / Mic]  (or [simulation/])
        │
        ├──► [perception/] ──► Typed PerceptionFrame (detections, gestures, voice STOP,
        │                      segmentation, depth+uncertainty, obstacles)
        │
        ├──► [mapping/]    ──► PoseEstimate (relative vs metric flag + covariance)
        │                      + WorldMapSnapshot (landmarks, obstacles, boundaries)
        │
        ▼
[core/ SafetySupervisor] ◄── High-Priority STOP Path (Open-Palm Gesture + Spoken "STOP" + HW E-STOP)
        │                    Watchdogs, stale-data checks, comms-loss fault, latched STOP
        ▼
[core/ WorldModel + TaskManager]
        ├──► FollowMeController      (gesture activation, distance keeping, target-loss stop)
        ├──► CoveragePlanner         (plowing / mowing / snow-removal passes, turns, progress)
        ▼
[core/ Deterministic Motion & Tool Arbitrator]
        ├──► [firmware/] (versioned framed protocol -> motors, steering, plow/mower/snow blade)
        └──► [android/]  (versioned JSON/TCP-WebSocket protocol <-> telemetry, map, work-area draw, STOP)
```

---

## 3. Implementation Phases

| Phase | Scope | Key Deliverables |
|---|---|---|
| **0** | Repository audit & plan | `docs/IMPLEMENTATION_PLAN.md` |
| **1** | Foundation, protocols, simulation | Root `CMakeLists.txt`, `Makefile`, `docs/PROTOCOL.md`, `simulation/` kinematic robot & sensor simulator |
| **2** | C++17 core & safety supervisor | `core/` typed interfaces, `WorldModel`, `TaskManager`, `SafetySupervisor` (high-priority latched STOP, watchdogs, stale-data/comms-loss faults, authorized reset) |
| **3** | Mapping & perception + replay | `mapping/` (wide-angle calibration, VO, sparse 3D, wheel/IMU metric scale, replay) & `perception/` (all 6 independent modules + training/eval scripts) |
| **4** | Follow Me & STOP integration | `FollowMeController` (gesture activation, distance control, target-loss safe stop), gesture/voice STOP priority bypass |
| **5** | Coverage planning & work tasks | `CoveragePlanner` (polygon boundary, parallel passes, headland turns, progress) + separate `Plowing`, `Mowing`, `SnowRemoval` configs & tool abstractions |
| **6** | Android 10+ application | `android/` Kotlin/Gradle app (`minSdk = 29`) with map view, touch boundary drawing, telemetry, task controls, STOP button, protocol client, simulated backend |
| **7** | Firmware & documentation | `firmware/` microcontroller protocol & reference C++ loop, `docs/ARCHITECTURE.md`, `docs/SAFETY.md`, `docs/LIMITATIONS.md`, root `README.md` |
| **8** | Verification & honest reporting | Compile & run all C++ tests, Python `pytest` suites, simulated end-to-end demo; document verified vs simulated vs unverified capabilities |

---

## 4. Key Risks & Mitigations

| Risk | Impact | Mitigation |
|---|---|---|
| Monocular scale ambiguity | Wrong following distance or pass spacing | Explicitly flag `ScaleMode::RELATIVE` vs `ScaleMode::METRIC`; fuse wheel odometry/IMU; prohibit autonomous metric coverage without metric scale or calibrated ground plane. |
| Wide-angle lens distortion | Warped geometry and inaccurate VO | Dedicated camera intrinsics + radial/tangential distortion model (`mapping/camera_model.py`) applied before VO and projection. |
| Neural model latency / failure on Raspberry Pi 5 | Delayed STOP or stale obstacle data | Independent high-priority STOP path, deterministic C++ watchdogs, mandatory safe stop on stale/missing perception, hardware E-STOP outside Linux/Android/NN. |
| Non-zero mechanical tool stopping time | Blade/auger hazard after STOP | `ToolController` models spin-down / retraction states (`STOPPING` -> `SAFE_STOPPED`), latches STOP, and requires explicit validated restart. |
| Missing trained weights & datasets | Perception models cannot detect real scenes out of the box | Clearly mark untrained/heuristic backends; never fabricate accuracy; provide clean training/eval scripts and replay-based tests. |
| Host lacks Android SDK / LibTorch / `cmake` | Cannot verify APK assembly or LibTorch link locally | Provide both `Makefile` and `CMakeLists.txt`; keep `core/` free of hard LibTorch dependency via typed interfaces; report unbuilt targets transparently. |

---

## 5. Acceptance Criteria

1. `core/` compiles cleanly with `g++ -std=c++17 -Wall -Wextra` via `make` (and provides `CMakeLists.txt`).
2. All C++ unit, safety-state, Follow Me, coverage-planning, and protocol tests pass.
3. Gesture STOP and spoken STOP preempt every active task, zero motion/tool commands, latch `STOPPED`, and reject unauthorized or invalid restarts.
4. Stale perception, target loss in Follow Me, and communication loss transition safely to stopped/fault states.
5. `mapping/` and `perception/` Python modules pass replay-based and unit tests under `pytest`.
6. Simulated end-to-end demonstration executes task selection, plowing/mowing/snow coverage planning, Follow Me, and high-priority STOP handling.
7. `android/` provides a complete Android 10+ (`minSdk 29`) Gradle project with simulated backend, map & boundary drawing, telemetry, and STOP controls, with build status honestly reported.
8. Documentation and root `README.md` clearly distinguish implemented, unit-tested, simulated, and hardware-validated features.

---

## 6. Verification Sprint Results & Dataset Readiness Audit

### 6.1 Dataset Readiness Audit

| Module | Existing Repo Data | Can Train Today? | Additional Data Required |
|---|---|---|---|
| Terrain Segmentation (`train/` + `perception/terrain_segmentation/`) | 1 RGB image + 1 mask (`datasets/train/`, `datasets/sample/`) | **No** (1 image, no `val/` or `test/` split) | >= 500–2,000 labeled frames across soil (`unplowed`/`plowed`), grass (`lawn_uncut`/`lawn_cut`), snow, and obstacles in daylight + IR. |
| Person Detection (`perception/person_tracking/`) | None | **No** (use pretrained COCO person model) | Pretrained ONNX/Hailo YOLOv8n/MobileNet-SSD weights + garden/IR validation clips. |
| Hand Gesture (`perception/hand_gesture/`) | None | **No** | Pretrained hand-landmark/gesture weights (e.g. HaGRID) + outdoor/gloved `FOLLOW_ACTIVATE` & `OPEN_PALM_STOP` clips. |
| Spoken STOP (`perception/voice_stop/`) | None | **No** | Pretrained 16 kHz KWS model (e.g. Speech Commands `"stop"`) + mower/motor background-noise augmentation. |
| Monocular Depth (`perception/depth_estimation/`) | None | **No** | Pretrained monocular depth ONNX (e.g. Depth-Anything-V2-Small) + calibrated metric validation sequences. |

### 6.2 Proposed Smallest Next Implementation Sprint

**Sprint N+1 — Provision Real Pretrained ONNX Weights & Real-Sequence Recording Pipeline:**
1. Install `onnxruntime` on dev host / Raspberry Pi 5 and deploy a single real pretrained **spoken `"STOP"` KWS ONNX model** + **pretrained COCO person detector ONNX model** into `perception/voice_stop/` and `perception/person_tracking/`.
2. Record a short calibrated wide-angle video + wheel-odometry/IMU sequence (30–60 s) using `scripts/capture.py` (extended with timestamps) to validate `mapping/evaluate_sequence.py` on real-world frames.
3. Build and run `./gradlew testDebugUnitTest assembleDebug` on a host with JDK 17 + Android SDK 34 to produce and verify `app-debug.apk`.
