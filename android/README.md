# AgroADAS Android Controller App (`android/`)

Standalone Android application targeting **Android 10 (API 29)** and above (`minSdk = 29`, `targetSdk = 34`, `applicationId = "com.agroadas.controller"`, `versionName = "1.0.0"`).

## Implemented Features

- Dual backend support directly from the top connection bar:
  - **`SIMULATED` (default)**: Built-in `SimulatedRobotBackend` implementing the `v1.0` state machine for offline UI testing without a Raspberry Pi.
  - **`TCP` (`TcpRobotClient`)**: Local-network line-delimited JSON TCP client connecting to the Raspberry Pi C++ server (`agroadas_robot_server`) on default port `8765` (`config/network.json`), with 500 ms heartbeats, 2000 ms stale-telemetry detection, automatic reconnection, and high-priority `STOP` flushing.
- Connection status, scale mode, and battery telemetry display.
- Current task, safety/fault state, and work-progress indicators.
- Interactive `RobotMapView` displaying robot pose & heading, mapped boundaries, obstacles, planned coverage routes, and touch-based polygon drawing for work-area selection.
- Task selector (`FOLLOW_ME`, `PLOWING`, `MOWING`, `SNOW_REMOVAL`) with Start, Pause, Cancel, Clear Area, Authorized Restart, and prominent **IMMEDIATE STOP** controls.

## Building Both APK Variants (Debug & Release)

Prerequisites:
- JDK 17+ (`JAVA_HOME` pointing to a full JDK with `javac`)
- Android SDK (`platforms;android-34`, `build-tools;34.0.0`) with `ANDROID_HOME` set
- Gradle 8.6 wrapper (included: `gradlew`, `gradlew.bat`, `gradle/wrapper/gradle-wrapper.jar`)

### One-Command Rebuild (Recommended)

Runs all debug & release unit tests, builds both APKs, refreshes `android/apk/`, and verifies package metadata and signatures:

Linux / macOS:
```bash
./android/build_apks.sh
# or from repo root:
make android-apks
```

Windows:
```cmd
android\build_apks.bat
```

### Direct Gradle Commands

Linux / macOS:
```bash
cd android
./gradlew testDebugUnitTest testReleaseUnitTest assembleDebug assembleRelease --no-daemon
```

Windows:
```cmd
cd android
gradlew.bat testDebugUnitTest testReleaseUnitTest assembleDebug assembleRelease --no-daemon
```

## APK Deliverables & Signing Status

| Deliverable | Size | Package / SDK | Signing Status |
|---|---|---|---|
| `android/apk/AgroADAS-debug.apk` | `11,620,004` bytes | `com.agroadas.controller` v`1.0.0` (`minSdk 29`, `targetSdk 34`) | **Debug-signed** (`CN=Android Debug`, built inside `agroadas-dev:cuda12.8-ubuntu24.04`) |
| `android/apk/AgroADAS-release.apk` | `9,875,151` bytes | `com.agroadas.controller` v`1.0.0` (`minSdk 29`, `targetSdk 34`) | **Debug-signed for local testing** (`CN=Android Debug`, **NOT production-signed**, built inside `agroadas-dev:cuda12.8-ubuntu24.04`) |

### Production Release Signing

No passwords, keystores, or private keys are committed to this repository. When no production keystore is configured, `android/app/build.gradle.kts` falls back to the local Android debug keystore so a valid, installable release APK can be produced for local testing.

To build a **production-signed** release APK, supply your own keystore via environment variables (or an uncommitted `android/keystore.properties`):

```bash
export AGROADAS_KEYSTORE_PATH=/path/to/agroadas-release.jks
export AGROADAS_KEYSTORE_PASSWORD=...
export AGROADAS_KEY_ALIAS=...
export AGROADAS_KEY_PASSWORD=...
./android/build_apks.sh
```

> **Upgrade compatibility note**: Android requires future updates of `com.agroadas.controller` to be signed with the same certificate. Switching from a debug-signed APK to a production-signed APK requires uninstalling the previous app first (`adb uninstall com.agroadas.controller`).

## Installing on an Android 10+ Device

Via `adb` (USB debugging enabled):
```bash
adb devices
adb install -r android/apk/AgroADAS-debug.apk
# or:
adb install -r android/apk/AgroADAS-release.apk
adb shell am start -n com.agroadas.controller/.MainActivity
```

Manual installation (sideload):
1. Copy `android/apk/AgroADAS-release.apk` (or `AgroADAS-debug.apk`) to the phone.
2. Tap the APK in the Files app and allow installing from unknown sources if prompted.
3. Launch **AgroADAS Robot**, enter `<raspberry-pi-ip>:8765`, and tap **Connect TCP**.

## Build & Test Verification Status

- **Unit Tests**: `SimulatedRobotBackendTest` (`2/2` passed) and `TcpRobotClientTest` (`2/2` passed) in both Debug and Release unit test tasks (`4/4` each).
- **APK Verification**: Both `android/apk/AgroADAS-debug.apk` and `android/apk/AgroADAS-release.apk` verified with `aapt2 dump badging` and `apksigner verify --print-certs`.
- **Device / Emulator Testing**: **Not performed** (`adb devices` empty — no physical Android device or emulator attached on this host). On-device UI interaction and physical robot testing remain unverified.

