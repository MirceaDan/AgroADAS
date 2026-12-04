# AgroADAS Reproducible GPU + C++17 + Python + Android SDK Development Environment
# Base: NVIDIA CUDA 12.8.1 + cuDNN 9 on Ubuntu 24.04 (native Blackwell / RTX 5080 sm_120 support)
FROM nvidia/cuda:12.8.1-cudnn-devel-ubuntu24.04

ARG DEBIAN_FRONTEND=noninteractive
ARG USER_NAME=agroadas
ARG USER_UID=1000
ARG USER_GID=1000

# Pinned Android toolchain versions
ARG ANDROID_CMDLINE_TOOLS_ZIP=commandlinetools-linux-11076708_latest.zip
ARG ANDROID_COMPILE_SDK=34
ARG ANDROID_BUILD_TOOLS=34.0.0

# Pinned PyTorch CUDA 12.8 versions (native sm_120 support for NVIDIA RTX 5080)
ARG TORCH_VERSION=2.7.1
ARG TORCHVISION_VERSION=0.22.1

# 1. Core OS packages, C++17 toolchain, JDK 17, Python 3.12, OpenCV runtime libs, diagnostics
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        g++ \
        make \
        cmake \
        pkg-config \
        libjsoncpp-dev \
        git \
        curl \
        unzip \
        ca-certificates \
        openjdk-17-jdk \
        python3 \
        python3-venv \
        python3-dev \
        python3-pip \
        libgl1 \
        libglib2.0-0 \
        iputils-ping \
        netcat-openbsd \
        procps \
    && rm -rf /var/lib/apt/lists/*

# 2. Configure JDK 17 and Android SDK 34
ENV JAVA_HOME=/usr/lib/jvm/java-17-openjdk-amd64
ENV ANDROID_HOME=/opt/android-sdk
ENV ANDROID_SDK_ROOT=/opt/android-sdk
ENV PATH="${ANDROID_HOME}/cmdline-tools/latest/bin:${ANDROID_HOME}/platform-tools:${ANDROID_HOME}/build-tools/${ANDROID_BUILD_TOOLS}:${JAVA_HOME}/bin:${PATH}"

RUN mkdir -p "${ANDROID_HOME}/cmdline-tools" \
    && curl -fsSL "https://dl.google.com/android/repository/${ANDROID_CMDLINE_TOOLS_ZIP}" -o /tmp/cmdline-tools.zip \
    && unzip -q /tmp/cmdline-tools.zip -d /tmp/cmdline-tools-extract \
    && mv /tmp/cmdline-tools-extract/cmdline-tools "${ANDROID_HOME}/cmdline-tools/latest" \
    && rm -rf /tmp/cmdline-tools.zip /tmp/cmdline-tools-extract \
    && SDK_PROXY_ARGS="" \
    && PROXY_URL="${https_proxy:-${HTTPS_PROXY:-${http_proxy:-${HTTP_PROXY:-}}}}" \
    && if [ -n "${PROXY_URL}" ]; then \
        PROXY_HOSTPORT="${PROXY_URL#http://}"; \
        PROXY_HOSTPORT="${PROXY_HOSTPORT#https://}"; \
        PROXY_HOSTPORT="${PROXY_HOSTPORT#*@}"; \
        PROXY_HOSTPORT="${PROXY_HOSTPORT%/}"; \
        PROXY_HOST="${PROXY_HOSTPORT%:*}"; \
        PROXY_PORT="${PROXY_HOSTPORT##*:}"; \
        if [ -n "${PROXY_HOST}" ] && [ -n "${PROXY_PORT}" ] && [ "${PROXY_HOST}" != "${PROXY_PORT}" ]; then \
            SDK_PROXY_ARGS="--proxy=http --proxy_host=${PROXY_HOST} --proxy_port=${PROXY_PORT}"; \
        fi; \
    fi \
    && yes | sdkmanager ${SDK_PROXY_ARGS} --licenses >/dev/null || true \
    && sdkmanager ${SDK_PROXY_ARGS} \
        "platform-tools" \
        "platforms;android-${ANDROID_COMPILE_SDK}" \
        "build-tools;${ANDROID_BUILD_TOOLS}" \
    && chmod -R a+rX "${ANDROID_HOME}"

# 3. Isolated Python virtual environment with PyTorch cu128 + ONNX Runtime GPU + pinned project deps
ENV VIRTUAL_ENV=/opt/agroadas-venv
ENV PATH="${VIRTUAL_ENV}/bin:${PATH}"
ENV PYTHONUNBUFFERED=1

COPY docker/requirements.txt /tmp/requirements.txt
RUN python3 -m venv "${VIRTUAL_ENV}" \
    && "${VIRTUAL_ENV}/bin/pip" install --no-cache-dir --upgrade pip==25.1.1 \
    && "${VIRTUAL_ENV}/bin/pip" install --no-cache-dir \
        --index-url https://download.pytorch.org/whl/cu128 \
        "torch==${TORCH_VERSION}+cu128" \
        "torchvision==${TORCHVISION_VERSION}+cu128" \
    && "${VIRTUAL_ENV}/bin/pip" install --no-cache-dir -r /tmp/requirements.txt \
    && rm -f /tmp/requirements.txt

# 4. Non-root user matching host UID/GID (handles Ubuntu 24.04 pre-existing UID 1000 'ubuntu')
RUN existing_user="$(getent passwd "${USER_UID}" | cut -d: -f1 || true)" \
    && if [ -n "${existing_user}" ] && [ "${existing_user}" != "${USER_NAME}" ]; then \
        userdel -r "${existing_user}" 2>/dev/null || userdel "${existing_user}" || true; \
    fi \
    && existing_group="$(getent group "${USER_GID}" | cut -d: -f1 || true)" \
    && if [ -z "${existing_group}" ]; then \
        groupadd -g "${USER_GID}" "${USER_NAME}"; \
    fi \
    && useradd -m -u "${USER_UID}" -g "${USER_GID}" -s /bin/bash "${USER_NAME}" \
    && mkdir -p /workspace /home/${USER_NAME}/.gradle /home/${USER_NAME}/.android /home/${USER_NAME}/.cache/torch \
    && chown -R "${USER_UID}:${USER_GID}" /workspace /home/${USER_NAME}

ENV GRADLE_USER_HOME=/home/${USER_NAME}/.gradle
ENV ANDROID_USER_HOME=/home/${USER_NAME}/.android
ENV TORCH_HOME=/home/${USER_NAME}/.cache/torch

USER ${USER_NAME}
WORKDIR /workspace

CMD ["/bin/bash"]
