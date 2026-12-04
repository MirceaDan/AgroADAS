# AgroADAS Docker-First Development & Verification Environment

All AgroADAS builds, unit tests, mapping/perception experiments, GPU smoke tests, TCP integration tests, and Android APK packaging are executed inside an isolated Docker container so the shared remote Bosch RTX 5080 host remains completely untouched.

## Image & Verified Toolchain Versions

- **Docker Image**: `agroadas-dev:cuda12.8-ubuntu24.04`
- **Base Image**: `nvidia/cuda:12.8.1-cudnn-devel-ubuntu24.04` (Ubuntu `24.04.1 LTS`, CUDA Toolkit `12.8.1`, cuDNN `9.7.1`)
- **Compose Service / Container Name**: `agroadas-dev` (`docker/compose.yaml`)
- **Host vs. Container CUDA Separation**:
  - **Host (read-only, administrator-managed)**: NVIDIA Driver `620.70.10` (CUDA UMD `13.5`), NVIDIA GeForce RTX 5080 (Blackwell `sm_120`, 16 GB VRAM), Docker `29.10.1`, NVIDIA Container Toolkit `1.20.2`.
  - **Container (isolated user-space)**: CUDA `12.8.1` + cuDNN `90701` — never installs or modifies the host driver.

| Component | Pinned / Verified Version inside Container |
|---|---|
| C++ Compiler / Build | `g++ 13.3.0`, `CMake 3.28.3`, `GNU Make 4.3` |
| Python (isolated venv `/opt/agroadas-venv`) | `Python 3.12.3` |
| PyTorch / TorchVision (CUDA 12.8, native `sm_120`) | `torch==2.7.1+cu128`, `torchvision==0.22.1+cu128` |
| ONNX Runtime (GPU) | `onnxruntime-gpu==1.22.0` (`CUDAExecutionProvider`, `TensorrtExecutionProvider`) |
| Core Python Packages (`docker/requirements.txt`) | `numpy==2.2.6`, `opencv-python-headless==4.11.0.86`, `pytest==8.3.5`, `scipy==1.15.2`, `matplotlib==3.10.1`, `tqdm==4.67.1` |
| Java / Android Toolchain | OpenJDK `17.0.21.1` (`JAVA_HOME=/usr/lib/jvm/java-17-openjdk-amd64`), Gradle `8.6` wrapper, Android SDK `platforms;android-34`, `build-tools;34.0.0`, `platform-tools` (`aapt2 2.19`, `apksigner 0.9`) |

## Host Prerequisites & Isolation Policy

- **Required on host (administrator-managed)**: Docker Engine with NVIDIA Container Toolkit (`nvidia` runtime), NVIDIA driver supporting CUDA 12.8+, sufficient disk space (~15 GB for image + caches), and approved corporate network/proxy access for initial image build and Gradle dependency population.
- **Strict host isolation**:
  - No host system packages, drivers, CUDA toolkits, Python, Java, or Docker daemon settings are modified.
  - Runs as a **non-root user** (`agroadas`, matching host `UID:GID` via `USER_UID`/`USER_GID` build args) so exported workspace files have clean ownership.
  - **Non-privileged** (`privileged: false`), **no Docker socket mount**, **no other users' home directories mounted**.
  - No signing keys, tokens, or proxy credentials are baked into Docker image layers. If a local corporate proxy is configured on the host, transient proxy variables are passed only at build/run time (never persisted via `ENV`).

## Persistent Volumes & Exported Artifacts

| Mount / Volume | Purpose |
|---|---|
| `.:/workspace` | Repository workspace (source code, build outputs, exported APKs & reports) |
| `agroadas_gradle_cache:/home/agroadas/.gradle` | Persistent Gradle wrapper & dependency cache |
| `agroadas_android_home:/home/agroadas/.android` | Persistent local Android debug keystore & SDK user state |
| `agroadas_torch_cache:/home/agroadas/.cache/torch` | Persistent downloaded model cache |

Exported host-accessible artifacts:
- Android APKs: `android/apk/AgroADAS-debug.apk` and `android/apk/AgroADAS-release.apk`
- Verification logs & JUnit/JSON reports: `artifacts/docker-verification/`

## Commands

### 1. Build the Image (and Rebuild After Dependency Changes)

```bash
# Automated full build + end-to-end containerized verification (recommended)
./scripts/docker_verify.sh

# Or build the image directly via Docker Compose
HOST_UID=$(id -u) HOST_GID=$(id -g) docker compose -f docker/compose.yaml build

# Rebuild from scratch after editing docker/Dockerfile or docker/requirements.txt
HOST_UID=$(id -u) HOST_GID=$(id -g) docker compose -f docker/compose.yaml build --no-cache
```

### 2. Enter an Interactive Shell in the Container

```bash
HOST_UID=$(id -u) HOST_GID=$(id -g) docker compose -f docker/compose.yaml run --rm agroadas-dev
```

### 3. Run Individual Verification Suites Inside the Container

All commands below execute inside `agroadas-dev:cuda12.8-ubuntu24.04` with GPU passthrough (`--gpus all`):

```bash
# GPU passthrough & CUDA/PyTorch/ONNX Runtime smoke test (RTX 5080)
docker run --rm --gpus all -v "$PWD:/workspace" -w /workspace \
  agroadas-dev:cuda12.8-ubuntu24.04 bash -lc "nvidia-smi && python3 scripts/docker_gpu_smoke.py"

# C++17 core + robot TCP server build & unit tests (7/7 suites)
docker run --rm --gpus all -v "$PWD:/workspace" -w /workspace \
  agroadas-dev:cuda12.8-ubuntu24.04 bash -lc "make clean && make all && make test-cpp"

# Simulated C++ end-to-end demo
docker run --rm --gpus all -v "$PWD:/workspace" -w /workspace \
  agroadas-dev:cuda12.8-ubuntu24.04 bash -lc "make demo"

# Python unit tests + real C++ TCP robot server integration tests (9/9 tests)
docker run --rm --gpus all -v "$PWD:/workspace" -w /workspace \
  agroadas-dev:cuda12.8-ubuntu24.04 bash -lc "python3 -m pytest -v tests/python"

# Mapping evaluation & perception CLIs
docker run --rm --gpus all -v "$PWD:/workspace" -w /workspace \
  agroadas-dev:cuda12.8-ubuntu24.04 bash -lc "\
    python3 -m mapping.evaluate_sequence && \
    python3 -m perception.terrain_segmentation.segmenter --mask datasets/sample/20231229_131009_mask.png && \
    python3 -m perception.depth_estimation.depth_estimator --image datasets/sample/20231229_131009.png --backend classical"

# Android unit tests & Debug/Release APK packaging -> android/apk/
# (Once agroadas_gradle_cache is populated, this works offline too)
docker run --rm --gpus all \
  -v "$PWD:/workspace" \
  -v agroadas_gradle_cache:/home/agroadas/.gradle \
  -v agroadas_android_home:/home/agroadas/.android \
  -w /workspace \
  agroadas-dev:cuda12.8-ubuntu24.04 bash -lc "./android/build_apks.sh"

# Re-run full verification suite without rebuilding the image
SKIP_BUILD=1 ./scripts/docker_verify.sh
```

## Notes on Reproducibility & Nondeterminism

- Python dependencies (`docker/requirements.txt`), PyTorch/TorchVision (`cu128`), Android SDK (`android-34`, `build-tools;34.0.0`), and base CUDA image (`12.8.1-cudnn-devel-ubuntu24.04`) are pinned.
- Remaining unavoidable sources of nondeterminism:
  - GPU floating-point kernel scheduling / cuDNN autotuning across hardware generations.
  - External model weight downloads (if/when trained weights are added) and corporate proxy TLS truststores (mounted read-only at runtime from `/etc/ssl/certs/java/cacerts` when present).
  - Android APK timestamps and debug keystore generation (persisted per named volume `agroadas_android_home`).

> **Deployment reminder**: Docker is the reproducible development, GPU experimentation, and build/test environment on the remote Bosch workstation. Installing the exported APK on an Android 10+ phone (`adb install -r android/apk/AgroADAS-debug.apk`) and deploying/connecting to a physical Raspberry Pi remain separate deployment steps documented in [`../headlessSetup.txt`](../headlessSetup.txt) and [`../android/README.md`](../android/README.md).
