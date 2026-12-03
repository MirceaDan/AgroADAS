# AgroADAS Android Controller App (`android/`)

Standalone Android application targeting **Android 10 (API 29)** and above (`minSdk = 29`, `targetSdk = 34`).

## Implemented Features

- Connection status, scale mode, and battery telemetry display.
- Current task, safety/fault state, and work-progress indicators.
- Interactive `RobotMapView` displaying robot pose & heading, mapped boundaries, obstacles, planned coverage routes, and touch-based polygon drawing for work-area selection.
- Task selector (`FOLLOW_ME`, `PLOWING`, `MOWING`, `SNOW_REMOVAL`) with Start, Pause, Cancel, Clear Area, Authorized Restart, and prominent **IMMEDIATE STOP** controls.
- Built-in `SimulatedRobotBackend` implementing the `v1.0` protocol state machine before physical robot hardware exists.

## Building a Debug APK & Running Unit Tests

Prerequisites:
- JDK 17+ (full JDK with `javac`, not JRE-only)
- Android SDK (`platforms;android-34`, `build-tools;34.0.0`) with `ANDROID_HOME` set
- Gradle 8.6+ (wrapper properties pinned in `gradle/wrapper/gradle-wrapper.properties`)

```bash
cd android
gradle wrapper --gradle-version 8.6   # generates gradlew + gradle-wrapper.jar once
./gradlew testDebugUnitTest           # runs SimulatedRobotBackendTest
./gradlew assembleDebug               # builds android/app/build/outputs/apk/debug/app-debug.apk
```

## Build Verification Status (Exact Missing Host Dependencies)

**Not compiled into an APK on this host.** Verified missing dependencies during sprint audit:
1. `javac` (JDK compiler — only OpenJDK 21 JRE `java` is installed)
2. `gradle` / `gradlew` wrapper JAR
3. Android SDK (`ANDROID_HOME` unset; `platforms;android-34` and `build-tools;34.0.0` not installed)

Do not assume APK installability until `./gradlew assembleDebug` succeeds on a machine with the above SDK installed.
