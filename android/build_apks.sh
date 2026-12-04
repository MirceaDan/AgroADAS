#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# Auto-detect local JDK 17 and Android SDK if not already set in environment
if [[ -z "${JAVA_HOME:-}" ]]; then
    if [[ -d "$HOME/.local/android-toolchain/jdk-17.0.21.1+2" ]]; then
        export JAVA_HOME="$HOME/.local/android-toolchain/jdk-17.0.21.1+2"
    fi
fi
if [[ -z "${ANDROID_HOME:-}" ]]; then
    if [[ -d "$HOME/Android/Sdk" ]]; then
        export ANDROID_HOME="$HOME/Android/Sdk"
    fi
fi

echo "==> Running Android unit tests and building Debug & Release APKs..."
./gradlew testDebugUnitTest testReleaseUnitTest assembleDebug assembleRelease --no-daemon

mkdir -p "$SCRIPT_DIR/apk"
cp -f "$SCRIPT_DIR/app/build/outputs/apk/debug/app-debug.apk" "$SCRIPT_DIR/apk/AgroADAS-debug.apk"
cp -f "$SCRIPT_DIR/app/build/outputs/apk/release/app-release.apk" "$SCRIPT_DIR/apk/AgroADAS-release.apk"

echo "==> Deliverables refreshed in $SCRIPT_DIR/apk/:"
ls -lh "$SCRIPT_DIR/apk/AgroADAS-debug.apk" "$SCRIPT_DIR/apk/AgroADAS-release.apk"

BUILD_TOOLS_DIR=""
if [[ -n "${ANDROID_HOME:-}" && -d "$ANDROID_HOME/build-tools" ]]; then
    BUILD_TOOLS_DIR="$(find "$ANDROID_HOME/build-tools" -maxdepth 1 -mindepth 1 -type d | sort -V | tail -n 1)"
fi

if [[ -n "$BUILD_TOOLS_DIR" && -x "$BUILD_TOOLS_DIR/apksigner" ]]; then
    for apk in "$SCRIPT_DIR/apk/AgroADAS-debug.apk" "$SCRIPT_DIR/apk/AgroADAS-release.apk"; do
        echo "==> Verifying $(basename "$apk"):"
        "$BUILD_TOOLS_DIR/aapt2" dump badging "$apk" | grep -E "package:|sdkVersion:|targetSdkVersion:" || true
        "$BUILD_TOOLS_DIR/apksigner" verify --print-certs "$apk"
    done
fi
