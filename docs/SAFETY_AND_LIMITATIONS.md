# Safety Architecture & Known Limitations

> **Disclaimer**: This repository implements software-level safety logic and simulated tests only. It is **not** functionally safety certified (e.g. ISO 13849 / ISO 25119 / IEC 61508) and has **not** been validated for physical stopping performance on real hardware.

## 1. Safety Layers

1. **Physical Emergency Stop (Hardware Layer — Independent of Software)**
   - A physical normally-closed (NC) E-STOP mushroom switch MUST break drive-motor and tool-actuator power directly via a safety relay, completely independent of Linux, Android, the C++ core, and any neural network.
2. **Microcontroller Watchdog Layer (`firmware/mcu_interface.hpp`)**
   - Enforces a 400 ms host-frame watchdog and XOR frame checksum verification. Any timeout, corrupted frame, or active physical E-STOP GPIO forces zero drive velocity and de-energizes the tool relay.
3. **High-Priority C++ Safety Supervisor (`core/src/safety_supervisor.cpp`)**
   - Open-palm STOP gesture, spoken `"STOP"`, Android STOP, and hardware E-STOP are processed **before** any task scheduling.
   - Preempts Follow Me, coverage navigation, and all tool operations; zeros motion; initiates tool shutdown; and **latches** `STOPPED_LATCHED` until an explicit authorized restart passes all preflight checks.
   - Enforces watchdogs on perception freshness (500 ms), localization freshness (500 ms), MCU heartbeat (500 ms), operator comms (2000 ms), and battery floor.
   - Prohibits any neural network or language model from issuing direct motor commands.
4. **Non-Zero Mechanical Stopping Time**
   - `IToolController` explicitly models `STOPPING` → `SAFE_STOPPED` spin-down/retraction latency. Authorized restart is rejected until the tool confirms `SAFE_STOPPED`.

## 2. Simulated/Replay Events vs. Real-World Recognition

- **STOP state machine tests (`tests/cpp/test_core.cpp`, `simulation/sim_demo.cpp`)** verify deterministic preemption, latching, watchdog expiry, non-zero tool spin-down, and preflight-gated restart using **injected/replayed** gesture and voice STOP events.
- **Replay tests do NOT prove real-world audio or visual recognition accuracy.** Real-world gesture STOP and spoken STOP performance cannot be claimed until pretrained/trained models are deployed and evaluated on recorded real-world outdoor audio (with motor/blade noise) and wide-angle RGB/IR video.

## 3. Known Limitations & Missing Assets

- **Untrained / Missing Neural Models**: No pretrained weights exist in this repository for person detection, hand gesture recognition, spoken `"STOP"` keyword spotting, monocular neural depth, or the existing `train/model.py` (`AgriBoundaryNet`) terrain segmenter. Neural loaders raise `MissingWeightsError` or `UnsupportedHardwareError`; stubs explicitly report `STUB_MISSING_WEIGHTS` / `MISSING_WEIGHTS`.
- **Minimal Dataset**: `datasets/train/` contains only 1 sample image/mask; `val/` and `test/` splits are absent.
- **Monocular Scale Ambiguity**: Pure monocular VO (`mapping/evaluate_sequence.py`) empirically exhibits unscaled/sign-ambiguous `RELATIVE` displacement (`scale_uncertainty = 1.0`). Metric coverage tasks require wheel odometry/IMU scale fusion (`METRIC`).
- **Android APK Runtime Verification**: The debug APK (`android/app/build/outputs/apk/debug/app-debug.apk`) compiles, passes JUnit tests (`SimulatedRobotBackendTest`), and passes `aapt2`/`apksigner` verification (`minSdk 29`, `targetSdk 34`), but no physical Android device or emulator was available on this host (`adb devices` empty). The backend is simulated and has not been tested against physical robot hardware.
- **Hardware Validation**: No physical Raspberry Pi 5, camera, microcontroller, or actuator tests have been executed.

## 4. Experimental Visual Tractor Initialization

The phone-camera "Visual tractor init (experimental)" flow (see `docs/research/AGROADAS_VISUAL_GEOLOCALIZATION.md`) only proposes a one-shot initial position that the user may confirm on the map. It is held phone-side, is never read by `PreflightGate`, is never sent to the robot, and issues no motion commands. It does not clear or bypass the STOP latch, 2D-pose requirement, obstacle checks, or approach-distance gate, and is shown as potentially stale once the robot moves. The supplied YOLO weights are not validated for ground-level imagery and no field accuracy has been measured.
