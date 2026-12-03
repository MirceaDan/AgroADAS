"""High-priority spoken 'STOP' keyword spotter interface.

Input contract:
    - pcm_f32: 1D float32 mono PCM audio in [-1.0, 1.0]
    - sample_rate_hz: int (expected 16000 Hz)
    - timestamp_ms: int
Output contract:
    - Optional[VoiceCommandEvent] with command=STOP and confidence in [0, 1].
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Optional

import numpy as np

from perception.common.types import (
    MissingWeightsError,
    ModelBackendKind,
    ModelWeightStatus,
    UnsupportedHardwareError,
    VoiceCommandEvent,
    VoiceCommandType,
    validate_model_file,
)


def compute_log_spectrum_features(pcm_f32: np.ndarray, sample_rate_hz: int, n_fft: int = 512) -> np.ndarray:
    """Deterministic audio framing and log-magnitude FFT preprocessing for KWS models."""
    if sample_rate_hz != 16000:
        raise ValueError(f"Expected 16000 Hz PCM audio, got {sample_rate_hz} Hz")
    audio = np.asarray(pcm_f32, dtype=np.float32).ravel()
    if audio.size < n_fft:
        audio = np.pad(audio, (0, n_fft - audio.size))
    hop = n_fft // 2
    frames = []
    window = np.hanning(n_fft).astype(np.float32)
    for start in range(0, audio.size - n_fft + 1, hop):
        spec = np.abs(np.fft.rfft(audio[start : start + n_fft] * window))
        frames.append(np.log1p(spec))
    return np.asarray(frames, dtype=np.float32)


class VoiceStopDetector(ABC):
    """Independent audio keyword spotter for immediate STOP preemption."""

    @property
    @abstractmethod
    def backend_kind(self) -> ModelBackendKind:
        ...

    @property
    @abstractmethod
    def weight_status(self) -> ModelWeightStatus:
        ...

    @abstractmethod
    def process_audio_chunk(
        self, pcm_f32: np.ndarray, sample_rate_hz: int, timestamp_ms: int
    ) -> Optional[VoiceCommandEvent]:
        ...


class OnnxVoiceStopDetector(VoiceStopDetector):
    """Pretrained neural KWS loader (e.g. Speech Commands 'stop' ONNX model).

    Raises MissingWeightsError if weights are absent, or UnsupportedHardwareError
    if onnxruntime or the requested accelerator is unavailable.
    """

    def __init__(self, model_path: Optional[Path], device: str = "cpu", threshold: float = 0.70):
        self.model_path = validate_model_file(model_path, "OnnxVoiceStopDetector")
        if device not in ("cpu",):
            raise UnsupportedHardwareError(f"Accelerator '{device}' is not supported on this host")
        if importlib.util.find_spec("onnxruntime") is None:
            raise UnsupportedHardwareError("onnxruntime is not installed in this Python environment")
        import onnxruntime as ort  # type: ignore

        self._session = ort.InferenceSession(str(self.model_path), providers=["CPUExecutionProvider"])
        self._input_name = self._session.get_inputs()[0].name
        self._threshold = threshold

    @property
    def backend_kind(self) -> ModelBackendKind:
        return ModelBackendKind.PRETRAINED_NEURAL

    @property
    def weight_status(self) -> ModelWeightStatus:
        return ModelWeightStatus.PRETRAINED_VERIFIED

    def process_audio_chunk(
        self, pcm_f32: np.ndarray, sample_rate_hz: int, timestamp_ms: int
    ) -> Optional[VoiceCommandEvent]:
        feats = compute_log_spectrum_features(pcm_f32, sample_rate_hz)[None, :, :]
        score = float(np.max(self._session.run(None, {self._input_name: feats})[0]))
        if score >= self._threshold:
            return VoiceCommandEvent(command=VoiceCommandType.STOP, confidence=min(1.0, score), timestamp_ms=timestamp_ms)
        return None


class UnweightedVoiceStopStub(VoiceStopDetector):
    """Honest stub when KWS weights are not yet provisioned."""

    @property
    def backend_kind(self) -> ModelBackendKind:
        return ModelBackendKind.STUB_MISSING_WEIGHTS

    @property
    def weight_status(self) -> ModelWeightStatus:
        return ModelWeightStatus.MISSING_WEIGHTS

    def process_audio_chunk(
        self, pcm_f32: np.ndarray, sample_rate_hz: int, timestamp_ms: int
    ) -> Optional[VoiceCommandEvent]:
        return None


class ReplayVoiceStopDetector(VoiceStopDetector):
    """Deterministic simulation/replay injector for safety-state testing.

    NOTE: This is NOT real-world speech recognition.
    """

    def __init__(self, trigger_timestamps_ms: set[int], confidence: float = 0.95):
        self._triggers = trigger_timestamps_ms
        self._confidence = confidence

    @property
    def backend_kind(self) -> ModelBackendKind:
        return ModelBackendKind.CLASSICAL_ALGORITHM

    @property
    def weight_status(self) -> ModelWeightStatus:
        return ModelWeightStatus.CLASSICAL_HEURISTIC

    def process_audio_chunk(
        self, pcm_f32: np.ndarray, sample_rate_hz: int, timestamp_ms: int
    ) -> Optional[VoiceCommandEvent]:
        if timestamp_ms in self._triggers:
            return VoiceCommandEvent(
                command=VoiceCommandType.STOP,
                confidence=self._confidence,
                timestamp_ms=timestamp_ms,
            )
        return None


def main() -> int:
    parser = argparse.ArgumentParser(description="AgroADAS Voice STOP Keyword Spotter CLI")
    parser.add_argument("--weights", type=Path, default=None)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    det = OnnxVoiceStopDetector(args.weights, device=args.device)
    res = det.process_audio_chunk(np.zeros(16000, dtype=np.float32), 16000, 1000)
    print(f"backend={det.backend_kind.value} triggered={res is not None}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
