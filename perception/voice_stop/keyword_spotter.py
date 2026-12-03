"""High-priority spoken 'STOP' keyword spotter interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional

import numpy as np

from perception.common.types import ModelWeightStatus, VoiceCommandEvent, VoiceCommandType


class VoiceStopDetector(ABC):
    """Independent audio keyword spotter for immediate STOP preemption.

    Intended to run on a dedicated low-latency thread/process independent of vision
    inference (e.g. openWakeWord / Porcupine / tiny CNN KWS on 16kHz PCM audio).
    """

    @property
    @abstractmethod
    def weight_status(self) -> ModelWeightStatus:
        ...

    @abstractmethod
    def process_audio_chunk(self, pcm_f32: np.ndarray, sample_rate_hz: int, timestamp_ms: int) -> Optional[VoiceCommandEvent]:
        ...


class UnweightedVoiceStopStub(VoiceStopDetector):
    """Honest stub when KWS weights are not yet provisioned."""

    @property
    def weight_status(self) -> ModelWeightStatus:
        return ModelWeightStatus.MISSING_WEIGHTS

    def process_audio_chunk(self, pcm_f32: np.ndarray, sample_rate_hz: int, timestamp_ms: int) -> Optional[VoiceCommandEvent]:
        return None


class ReplayVoiceStopDetector(VoiceStopDetector):
    """Deterministic replay detector for safety-state and integration testing."""

    def __init__(self, trigger_timestamps_ms: set[int], confidence: float = 0.95):
        self._triggers = trigger_timestamps_ms
        self._confidence = confidence

    @property
    def weight_status(self) -> ModelWeightStatus:
        return ModelWeightStatus.CLASSICAL_HEURISTIC

    def process_audio_chunk(self, pcm_f32: np.ndarray, sample_rate_hz: int, timestamp_ms: int) -> Optional[VoiceCommandEvent]:
        if timestamp_ms in self._triggers:
            return VoiceCommandEvent(
                command=VoiceCommandType.STOP,
                confidence=self._confidence,
                timestamp_ms=timestamp_ms,
            )
        return None
