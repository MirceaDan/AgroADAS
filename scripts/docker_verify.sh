#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
IMAGE_NAME="${AGROADAS_IMAGE:-agroadas-dev:cuda12.8-ubuntu24.04}"
REPORT_DIR="${REPO_ROOT}/artifacts/docker-verification"
SKIP_BUILD="${SKIP_BUILD:-0}"

HOST_UID="$(id -u)"
HOST_GID="$(id -g)"

mkdir -p "${REPORT_DIR}"

echo "============================================================"
echo "AgroADAS Docker-First Build & End-to-End Verification"
echo "  Image:      ${IMAGE_NAME}"
echo "  Workspace:  ${REPO_ROOT}"
echo "  Reports:    ${REPORT_DIR}"
echo "============================================================"

# Build image (pass transient proxy build-args if present on host; never persisted in image)
if [[ "${SKIP_BUILD}" != "1" ]]; then
    echo "==> [Host] Building Docker image ${IMAGE_NAME}..."
    BUILD_ARGS=(
        --network=host
        --build-arg "USER_UID=${HOST_UID}"
        --build-arg "USER_GID=${HOST_GID}"
        -f "${REPO_ROOT}/docker/Dockerfile"
        -t "${IMAGE_NAME}"
    )
    for var in http_proxy https_proxy no_proxy HTTP_PROXY HTTPS_PROXY NO_PROXY; do
        if [[ -n "${!var:-}" ]]; then
            BUILD_ARGS+=(--build-arg "${var}=${!var}")
        fi
    done
    docker build "${BUILD_ARGS[@]}" "${REPO_ROOT}"
fi

# Prepare runtime flags (non-privileged, GPU passthrough, persistent caches, no Docker socket)
RUN_FLAGS=(
    --rm
    --gpus all
    -v "${REPO_ROOT}:/workspace"
    -v "agroadas_gradle_cache:/home/agroadas/.gradle"
    -v "agroadas_android_home:/home/agroadas/.android"
    -v "agroadas_torch_cache:/home/agroadas/.cache/torch"
    -w /workspace
)

# If host uses a local corporate proxy (e.g., 127.0.0.1:3128), pass transient runtime env only
PROXY_URL="${https_proxy:-${HTTPS_PROXY:-${http_proxy:-${HTTP_PROXY:-}}}}"
if [[ -n "${PROXY_URL}" ]]; then
    RUN_FLAGS+=(--network=host)
    for var in http_proxy https_proxy no_proxy HTTP_PROXY HTTPS_PROXY NO_PROXY; do
        if [[ -n "${!var:-}" ]]; then
            RUN_FLAGS+=(-e "${var}=${!var}")
        fi
    done
    # Derive Java/Gradle proxy properties transiently without logging credentials
    PROXY_HP="${PROXY_URL#http://}"
    PROXY_HP="${PROXY_HP#https://}"
    PROXY_HP="${PROXY_HP#*@}"
    PROXY_HP="${PROXY_HP%/}"
    P_HOST="${PROXY_HP%:*}"
    P_PORT="${PROXY_HP##*:}"
    if [[ -n "${P_HOST}" && -n "${P_PORT}" && "${P_HOST}" != "${P_PORT}" ]]; then
        G_OPTS="-Dhttp.proxyHost=${P_HOST} -Dhttp.proxyPort=${P_PORT} -Dhttps.proxyHost=${P_HOST} -Dhttps.proxyPort=${P_PORT}"
        if [[ -r "/etc/ssl/certs/java/cacerts" ]]; then
            RUN_FLAGS+=(-v "/etc/ssl/certs/java/cacerts:/tmp/host-java-cacerts:ro")
            G_OPTS="${G_OPTS} -Djavax.net.ssl.trustStore=/tmp/host-java-cacerts"
        fi
        RUN_FLAGS+=(-e "GRADLE_OPTS=${G_OPTS}")
    fi
fi

run_in_container() {
    local step_name="$1"
    local log_file="${REPORT_DIR}/${step_name}.log"
    shift
    echo ""
    echo "==> [Container] ${step_name}"
    docker run "${RUN_FLAGS[@]}" "${IMAGE_NAME}" bash -lc "$*" 2>&1 | tee "${log_file}"
}

run_in_container "01-toolchain-versions" '
    set -e
    echo "User: $(id)"
    echo "OS: $(grep PRETTY_NAME /etc/os-release)"
    echo "GCC: $(g++ --version | head -n 1)"
    echo "CMake: $(cmake --version | head -n 1)"
    echo "Make: $(make --version | head -n 1)"
    echo "Python: $(python3 --version)"
    echo "Java: $(java -version 2>&1 | head -n 1)"
    echo "Javac: $(javac -version 2>&1)"
    echo "ANDROID_HOME: ${ANDROID_HOME}"
    echo "aapt2: $(aapt2 version 2>&1)"
    echo "apksigner: $(apksigner --version 2>&1)"
    nvidia-smi
'

run_in_container "02-gpu-smoke-test" '
    set -e
    python3 scripts/docker_gpu_smoke.py | tee artifacts/docker-verification/gpu-smoke-report.json
'

run_in_container "03-cpp-build-and-tests" '
    set -e
    make clean && make all && make test-cpp
'

run_in_container "04-sim-demo" '
    set -e
    make demo
'

run_in_container "05-python-and-tcp-integration-tests" '
    set -e
    python3 -m pytest -v --junitxml=artifacts/docker-verification/pytest-report.xml tests/python
'

run_in_container "06-mapping-and-perception-clis" '
    set -e
    echo "--- Mapping Evaluation ---"
    python3 -m mapping.evaluate_sequence | tee artifacts/docker-verification/mapping-eval.json
    echo "--- Terrain Phi(B) on Real Sample Mask ---"
    python3 -m perception.terrain_segmentation.segmenter --mask datasets/sample/20231229_131009_mask.png
    echo "--- Classical Depth Baseline ---"
    python3 -m perception.depth_estimation.depth_estimator --image datasets/sample/20231229_131009.png --backend classical
    echo "--- Classical Person Tracker ---"
    python3 -m perception.person_tracking.tracker --image datasets/sample/20231229_131009.png --backend classical
'

run_in_container "07-android-tests-and-apks" '
    set -e
    ./android/build_apks.sh
    cp -f android/app/build/test-results/testDebugUnitTest/*.xml artifacts/docker-verification/ 2>/dev/null || true
'

echo ""
echo "============================================================"
echo "ALL DOCKERIZED VERIFICATION STEPS PASSED!"
echo "Exported APKs:"
ls -lh "${REPO_ROOT}/android/apk/AgroADAS-debug.apk" "${REPO_ROOT}/android/apk/AgroADAS-release.apk"
echo "Exported logs & reports: ${REPORT_DIR}"
ls -lh "${REPORT_DIR}"
echo "============================================================"
