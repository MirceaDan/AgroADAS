# AgroADAS — Autonomous Garden Robot Software Platform

<img width="1280" height="719" alt="20231229_131009_mask" src="https://github.com/user-attachments/assets/de2b993c-076d-4a1f-9570-0b951474f33c" />

Strive for this and guide agricultural machinery to cover the entire unplowed surface as terrain changes — extended into a modular C++17, Python, Firmware, and Android 10+ autonomous garden robot software platform.

## Capabilities

1. **Follow Me**: Person detection interface, persistent tracking, explicit activation hand gesture, configurable distance/speed limits, user-stop detection, and target-loss safe stop.
2. **Immediate STOP & Safety**: High-priority open-palm gesture STOP, spoken `"STOP"`, Android STOP, and hardware E-STOP preemption with latched stop state, non-zero mechanical tool stopping time, watchdogs, and explicit authorized restart.
3. **Plowing**: Polygon work-area coverage planning, plow tool abstraction, and preservation of existing AgroADAS semantic segmentation (`background`, `unplowed`, `plowed`) and $\Phi(B)$ waypoint extraction.
4. **Mechanical Mowing**: Systematic lawn coverage planning and mower tool hardware abstraction.
5. **Snow Removal**: Driveway/yard coverage planning and snow-plow attachment control.

## Repository Layout

| Directory | Purpose |
|---|---|
| `core/` | Deterministic C++17 central application (`WorldModel`, `SafetySupervisor`, `FollowMeController`, `CoveragePlanner`, `TaskManager`, `protocol`). |
| `mapping/` | Wide-angle distortion model, monocular ORB visual odometry, sparse 3D triangulation, wheel/IMU metric scale fusion, `WorldMap`, and replay mode. |
| `perception/` | Independent modules: `person_tracking/`, `hand_gesture/`, `voice_stop/`, `terrain_segmentation/`, `depth_estimation/`, `obstacle_traversability/`. |
| `simulation/` | Deterministic C++17 simulation harness and end-to-end demo (`sim_demo.cpp`). |
| `android/` | Standalone Android 10+ (`minSdk 29`) Kotlin + Gradle app with map view, touch boundary drawing, telemetry, task controls, STOP button, and simulated backend. |
| `firmware/` | Microcontroller safety watchdog & checksummed UART protocol (`mcu_interface.hpp`). |
| `tests/` | C++ unit/safety/firmware tests (`tests/cpp/`) and Python `pytest` mapping/perception/replay tests (`tests/python/`). |
| `docs/` | `IMPLEMENTATION_PLAN.md`, `PROTOCOL.md`, `SAFETY_AND_LIMITATIONS.md`. |
| `train/`, `agroadas_inference/`, `scripts/`, `SteerByWire_POC/` | Preserved existing AgroADAS training, Raspberry Pi inference, capture, and steering POC assets. |

## Build, Test & Demo

```bash
# Build C++ core and run all C++ and Python tests
make test

# Run simulated end-to-end demonstration
make demo

# CMake build (Raspberry Pi 5 / standard CMake hosts)
cmake -S . -B build && cmake --build build && ctest --test-dir build --output-on-failure
```

Android Debug APK build instructions are in [`android/README.md`](android/README.md).

## Verification Status Classification

| Feature | Classification | Evidence / Notes |
|---|---|---|
| C++17 Core (`WorldModel`, `SafetySupervisor`, `TaskManager`, `FollowMeController`, `CoveragePlanner`, `protocol`) | **Implemented and tested with unit tests** | `make clean && make test-cpp` (7/7 suites pass, zero warnings). |
| High-Priority STOP State Machine (Gesture/Voice/Android/HW E-STOP, Watchdogs, Latching, Preflight Restart) | **Implemented and tested with unit tests** + **Tested in simulation** | Verified in `tests/cpp/test_core.cpp` and `simulation/sim_demo.cpp` using simulated/replayed triggers (NOT real-world recognition). |
| MCU Watchdog & Hardware E-STOP Safety Logic (`firmware/mcu_interface.hpp`) | **Implemented and tested with unit tests** | Unit-tested in `tests/cpp/test_core.cpp`; not flashed to physical MCU. |
| Wide-Angle Calibration, Monocular VO, Scale Fusion, Replay (`mapping/`) | **Implemented and tested with unit tests** + **Tested in simulation** | `python3 -m mapping.evaluate_sequence` & `make test-py` (8/8 pass) on calibrated 3D synthetic sequence; relative vs metric kept separate. |
| Terrain Boundary-to-Waypoint Operator $\Phi(B)$ (`perception/terrain_segmentation/`) | **Validated against recorded real-world data** | Executed on real sample mask `datasets/sample/20231229_131009_mask.png` via CLI and `pytest`. |
| Classical Perception Baselines (`ClassicalMotionPersonDetector`, `GroundPlaneDepthBaseline`, `TraversabilityEstimator`) | **Implemented and tested with unit tests** | Executed on real sample image `datasets/sample/20231229_131009.png` and synthetic tests; classical heuristics only. |
| Neural Perception Models (Person ONNX, Gesture ONNX, Voice STOP ONNX, Depth ONNX, `AgriBoundaryNet` TorchScript) | **Stubbed or missing** | Loaders, preprocessing, and `MissingWeightsError`/`UnsupportedHardwareError` tested; no trained/pretrained weights or `onnxruntime`/`torchvision` on host. |
| Android 10+ Application (`android/`) | **Implemented and tested with unit tests** + **Compiled but not functionally validated on device** | Debug APK built and verified (`android/app/build/outputs/apk/debug/app-debug.apk`, 11,604,396 bytes, `com.agroadas.controller`, `minSdk 29`, `targetSdk 34`); `SimulatedRobotBackendTest` (2/2) passed. No emulator/device attached (`adb devices` empty), so on-device UI/runtime testing is not yet verified. |
| Existing `agroadas_inference/` (Pi LibTorch + libcamera) & Physical Robot / Hardware E-STOP | **Hardware-validated: None** *(not hardware-validated)* | No physical Raspberry Pi 5, camera, MCU, or actuator tests run; not safety-certified. |
