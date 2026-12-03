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

## Verification Status

| Feature | Status | Notes |
|---|---|---|
| C++17 Core, Safety Supervisor, Follow Me, Coverage Planner, Protocol, MCU Watchdog | **Implemented & Unit-Tested** | Verified via `make test-cpp` and `make demo`. |
| Mapping (Calibration, VO, Metric vs Relative Scale, Replay) & Perception Interfaces | **Implemented & Tested (Replay/Unit)** | Verified via `make test-py` (including real AgroADAS sample mask). |
| Neural Perception Weights (Person, Gesture, Voice STOP, Depth, Terrain) | **Not Trained / Missing Weights** | Interfaces & training check CLI provided; stubs report `MISSING_WEIGHTS` honestly. |
| Android 10+ App (`android/`) | **Implemented, APK Not Built Here** | Android SDK & Gradle are not installed on this host. |
| Physical Robot / Raspberry Pi 5 / Hardware E-STOP | **Not Hardware-Validated** | Software-level safety & simulated tests only; not safety-certified. |
