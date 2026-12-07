# Isolated, reproducible training & ONNX export image for the AgroADAS tractor detector.
# Inherits the existing AgroADAS CUDA 12.8 / RTX 5080 (sm_120) development image without
# modifying host toolchains or polluting the base image.
FROM agroadas-dev:cuda12.8-ubuntu24.04

USER root

RUN "${VIRTUAL_ENV}/bin/pip" install --no-cache-dir \
        "ultralytics==8.3.107" \
        "onnx==1.17.0" \
        "pyyaml==6.0.2" \
        "albumentations==2.0.5" \
        "imagehash==4.3.2"

USER agroadas
WORKDIR /workspace
