#!/usr/bin/env python3
"""Minimal CUDA + PyTorch + ONNX Runtime GPU smoke test for AgroADAS Docker container."""

from __future__ import annotations

import json
import sys
import time


def main() -> int:
    report = {
        "python": sys.version.split()[0],
        "torch": {},
        "onnxruntime": {},
        "gpu_verified": False,
    }

    # 1. PyTorch CUDA smoke test (matmul + Conv2d on RTX 5080 sm_120)
    import torch

    report["torch"]["version"] = torch.__version__
    report["torch"]["cuda_version"] = torch.version.cuda
    report["torch"]["cudnn_version"] = torch.backends.cudnn.version()
    report["torch"]["cuda_available"] = bool(torch.cuda.is_available())

    if not torch.cuda.is_available():
        print(json.dumps(report, indent=2))
        print("ERROR: torch.cuda.is_available() is False inside container.", file=sys.stderr)
        return 1

    device = torch.device("cuda")
    props = torch.cuda.get_device_properties(0)
    report["torch"]["device_name"] = props.name
    report["torch"]["compute_capability"] = f"{props.major}.{props.minor}"
    report["torch"]["total_memory_mib"] = round(props.total_memory / (1024 * 1024), 1)

    # Execute actual CUDA tensor ops + Conv2d (verifies native sm_120 kernel execution)
    t0 = time.perf_counter()
    a = torch.randn((512, 512), device=device, dtype=torch.float32)
    b = torch.randn((512, 512), device=device, dtype=torch.float32)
    c = torch.matmul(a, b)
    conv = torch.nn.Conv2d(3, 16, kernel_size=3, padding=1).to(device)
    x = torch.randn((1, 3, 224, 224), device=device, dtype=torch.float32)
    y = conv(x)
    torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    report["torch"]["matmul_sum_finite"] = bool(torch.isfinite(c.sum()).item())
    report["torch"]["conv2d_out_shape"] = list(y.shape)
    report["torch"]["smoke_elapsed_ms"] = round(elapsed_ms, 2)

    # 2. ONNX Runtime GPU provider check
    import onnxruntime as ort

    providers = ort.get_available_providers()
    report["onnxruntime"]["version"] = ort.__version__
    report["onnxruntime"]["available_providers"] = providers
    report["onnxruntime"]["cuda_provider_available"] = "CUDAExecutionProvider" in providers

    report["gpu_verified"] = bool(
        report["torch"]["cuda_available"]
        and report["torch"]["matmul_sum_finite"]
        and report["onnxruntime"]["cuda_provider_available"]
    )

    print(json.dumps(report, indent=2))
    return 0 if report["gpu_verified"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
