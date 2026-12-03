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

## 2. Known Limitations & Missing Assets

- **Untrained Neural Models**: No pretrained weights exist in this repository for person detection, hand gesture recognition, spoken `"STOP"` keyword spotting, monocular neural depth, or the existing `train/model.py` (`AgriBoundaryNet`) terrain segmenter. Unweighted stubs explicitly report `MISSING_WEIGHTS` and do not fabricate detections.
- **Minimal Dataset**: `datasets/train/` contains only 1 sample image/mask; `val/` and `test/` splits are absent.
- **Monocular Scale Ambiguity**: Pure monocular VO produces `RELATIVE` pose only; metric coverage tasks require wheel odometry/IMU scale fusion (`METRIC`).
- **Android APK Build**: Gradle and Android SDK 34 are not installed on the current development host, so APK assembly has not been executed here.
- **Hardware Validation**: No physical Raspberry Pi 5, camera, microcontroller, or actuator tests have been executed.
