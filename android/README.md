# AgroADAS Android Controller App (`android/`)

Standalone Android application targeting **Android 10 (API 29)** and above (`minSdk = 29`, `targetSdk = 34`).

## Implemented Features

- Connection status, scale mode, and battery telemetry display.
- Current task, safety/fault state, and work-progress indicators.
- Interactive `RobotMapView` displaying robot pose & heading, mapped boundaries, obstacles, planned coverage routes, and touch-based polygon drawing for work-area selection.
- Task selector (`FOLLOW_ME`, `PLOWING`, `MOWING`, `SNOW_REMOVAL`) with Start, Pause, Cancel, Clear Area, Authorized Restart, and prominent **IMMEDIATE STOP** controls.
- Built-in `SimulatedRobotBackend` implementing the `v1.0` protocol state machine before physical robot hardware exists.

## Building a Debug APK

Prerequisites:
- JDK 17+
- Android SDK (Platform 34, Build-Tools 34.0.0) with `ANDROID_HOME` set
- Gradle 8.6+ (or generate Gradle wrapper with `gradle wrapper`)

```bash
cd android
gradle assembleDebug
# Output APK:
# android/app/build/outputs/apk/debug/app-debug.apk
```

## Build Verification Status

**Not yet compiled into an APK in this development environment** because neither Gradle nor the Android SDK (`ANDROID_HOME`) is installed on this host. Do not assume installability until `gradle assembleDebug` succeeds on a machine with Android SDK 34 installed.
