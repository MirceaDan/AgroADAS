# AgroADAS — Autonomous Garden Robot Software Platform

<img width="1280" height="719" alt="20231229_131009_mask" src="https://github.com/user-attachments/assets/de2b993c-076d-4a1f-9570-0b951474f33c" />

Strive for this and guide agricultural machinery to cover the entire unplowed surface as terrain changes — extended into a modular C++17, Python, Firmware, and Android 10+ autonomous garden robot software platform.

## Capabilities

1. **Follow Me**: Person detection interface, persistent tracking, explicit activation hand gesture, configurable distance/speed limits, user-stop detection, and target-loss safe stop.
2. **Immediate STOP & Safety**: High-priority open-palm gesture STOP, spoken `"STOP"`, Android STOP, and hardware E-STOP preemption with latched stop state, non-zero mechanical tool stopping time, watchdogs, and explicit authorized restart.
3. **Plowing**: Polygon work-area coverage planning, plow tool abstraction, and preservation of existing AgroADAS semantic segmentation (`background`, `unplowed`, `plowed`) and $\Phi(B)$ waypoint extraction.
4. **Mechanical Mowing**: Systematic lawn coverage planning and mower tool hardware abstraction.
5. **Snow Removal**: Driveway/yard coverage planning and snow-plow attachment control.

## System Architecture

```mermaid
flowchart LR
    subgraph Android["Android 10+ Phone (Local Wi-Fi / LAN)"]
        UI["MainActivity + RobotMapView"]
        SimClient["SimulatedRobotBackend (offline fallback)"]
        TcpClient["TcpRobotClient (Protocol v1.0)"]
        UI --> SimClient
        UI --> TcpClient
    end

    subgraph Pi["Raspberry Pi 5 (Linux / aarch64)"]
        NetCfg["config/network.json (port 8765)"]
        Server["agroadas_robot_server (C++17 TCP Server + TaskManager + SafetySupervisor)"]
        SimHW["SimulatedVehicleController & SimulatedToolController (active today)"]
        Perc["perception/ & mapping/ (Python CLIs — not yet IPC-wired)"]
        Inf["agroadas_inference/ (standalone LibTorch + libcamera app)"]
        NetCfg -.-> Server
        Server --> SimHW
        Perc -. "planned IPC" .-> Server
        Inf -. "separate binary" .-> Pi
    end

    subgraph HW["Physical Robot Hardware (NOT yet connected)"]
        MCU["Microcontroller (UART 115200 8N1, $AGRO,v1,...*CS, 400ms watchdog)"]
        ESTOP["Physical NC E-STOP Relay (independent of software)"]
    end

    TcpClient <-->|"Line-delimited JSON TCP :8765 (10 Hz telemetry + STOP/commands)"| Server
    Server -. "planned UART" .-> MCU
    ESTOP -. "hardwired power cut" .-> MCU
```

For full end-to-end setup, Raspberry Pi deployment, networking, inference status, safety startup sequence, and offline operation, see [`headlessSetup.txt`](headlessSetup.txt).

## Repository Layout

| Directory / File | Purpose |
|---|---|
| `core/` | Deterministic C++17 central application (`WorldModel`, `SafetySupervisor`, `FollowMeController`, `CoveragePlanner`, `TaskManager`, `protocol`, `RobotTcpServer`). |
| `config/network.json` | Single consistent network configuration source (default bind `0.0.0.0`, port `8765`, protocol `1.0`, 10 Hz telemetry, 2000 ms watchdog). |
| `mapping/` | Wide-angle distortion model, monocular ORB visual odometry, sparse 3D triangulation, wheel/IMU metric scale fusion, `WorldMap`, and replay mode. |
| `perception/` | Independent modules: `person_tracking/`, `hand_gesture/`, `voice_stop/`, `terrain_segmentation/`, `depth_estimation/`, `obstacle_traversability/`. |
| `simulation/` | Deterministic C++17 simulation harness and end-to-end demo (`sim_demo.cpp`). |
| `android/` | Standalone Android 10+ (`minSdk 29`) Kotlin + Gradle app (`TcpRobotClient` + `SimulatedRobotBackend`) and packaged APKs in `android/apk/`. |
| `firmware/` | Microcontroller safety watchdog & checksummed UART protocol (`mcu_interface.hpp`). |
| `tests/` | C++ unit/safety/firmware tests (`tests/cpp/`) and Python `pytest` mapping/perception/TCP-server integration tests (`tests/python/`). |
| `docs/` | `IMPLEMENTATION_PLAN.md`, `PROTOCOL.md`, `SAFETY_AND_LIMITATIONS.md`. |
| `headlessSetup.txt` | Complete end-to-end development, Raspberry Pi deployment, server/client, inference, safety, and offline operation guide. |
| `train/`, `agroadas_inference/`, `scripts/`, `SteerByWire_POC/` | Preserved existing AgroADAS training, Raspberry Pi LibTorch inference, capture, and steering POC assets. |

## Build, Test & Run

```bash
# Build C++ core + robot TCP server and run all C++ and Python tests (incl. TCP integration test)
make all && make test

# Start the C++ robot TCP server (default 0.0.0.0:8765 from config/network.json)
make server

# Run simulated end-to-end demonstration
make demo

# Build & verify both Android APKs -> android/apk/AgroADAS-debug.apk & AgroADAS-release.apk
make android-apks

# CMake build (Raspberry Pi 5 / standard CMake hosts)
cmake -S . -B build && cmake --build build && ctest --test-dir build --output-on-failure
```

Detailed Android build, signing, and installation instructions are in [`android/README.md`](android/README.md).

## Verification Status Classification

| Feature | Classification | Evidence / Notes |
|---|---|---|
| C++17 Core (`WorldModel`, `SafetySupervisor`, `TaskManager`, `FollowMeController`, `CoveragePlanner`, `protocol`) | **Implemented and tested with unit tests** | `make clean && make test-cpp` (7/7 suites pass, zero warnings). |
| C++17 Robot TCP Server (`build/agroadas_robot_server`, port `8765`, Protocol `v1.0`) | **Implemented and tested in simulated end-to-end integration** | `tests/python/test_robot_server_integration.py` verifies connection, 10 Hz telemetry, Follow Me, coverage work area, STOP latching, comms-loss safe stop & recovery, and invalid command rejection against the real server binary (with simulated vehicle/tool controllers). |
| High-Priority STOP State Machine (Gesture/Voice/Android/HW E-STOP, Watchdogs, Latching, Preflight Restart) | **Implemented and tested with unit tests** + **Tested in simulation** | Verified in `tests/cpp/test_core.cpp`, `simulation/sim_demo.cpp`, and TCP integration tests using simulated/replayed triggers (NOT real-world recognition). |
| MCU Watchdog & Hardware E-STOP Safety Logic (`firmware/mcu_interface.hpp`) | **Implemented and tested with unit tests** | Unit-tested in `tests/cpp/test_core.cpp`; not flashed to physical MCU. |
| Wide-Angle Calibration, Monocular VO, Scale Fusion, Replay (`mapping/`) | **Implemented and tested with unit tests** + **Tested in simulation** | `python3 -m mapping.evaluate_sequence` & `make test-py` (9/9 pass) on calibrated 3D synthetic sequence; relative vs metric kept separate. |
| Terrain Boundary-to-Waypoint Operator $\Phi(B)$ (`perception/terrain_segmentation/`) | **Validated against recorded real-world data** | Executed on real sample mask `datasets/sample/20231229_131009_mask.png` via CLI and `pytest`. |
| Classical Perception Baselines (`ClassicalMotionPersonDetector`, `GroundPlaneDepthBaseline`, `TraversabilityEstimator`) | **Implemented and tested with unit tests** | Executed on real sample image `datasets/sample/20231229_131009.png` and synthetic tests; classical heuristics only. |
| Neural Perception Models (Person ONNX, Gesture ONNX, Voice STOP ONNX, Depth ONNX, `AgriBoundaryNet` TorchScript) | **Stubbed or missing** | Loaders, preprocessing, and `MissingWeightsError`/`UnsupportedHardwareError` tested; no trained/pretrained weights on host. |
| Android 10+ Application (`android/`, `TcpRobotClient` + `SimulatedRobotBackend`) | **Implemented and tested with unit tests** + **Compiled & packaged (not validated on device)** | `android/apk/AgroADAS-debug.apk` (`11,704,992` bytes, debug-signed) and `android/apk/AgroADAS-release.apk` (`9,875,151` bytes, debug-signed for local testing — NOT production-signed) built and verified via `aapt2`/`apksigner`; `SimulatedRobotBackendTest` (2/2) and `TcpRobotClientTest` (2/2) pass in debug & release. No emulator/device attached (`adb devices` empty). |
| Existing `agroadas_inference/` (Pi LibTorch + libcamera) & Physical Robot / Hardware E-STOP | **Hardware-validated: None** *(not hardware-validated)* | Separate standalone binary; no physical Raspberry Pi 5, camera, MCU, or actuator tests run; not safety-certified. |
