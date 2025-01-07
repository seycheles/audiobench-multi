"""Benchmark task implementations."""

from audiobench.tasks.asr import ASRTask
from audiobench.tasks.emotion import EmotionTask
from audiobench.tasks.speaker_id import SpeakerIdTask
from audiobench.tasks.noise_robust import NoiseRobustASRTask

__all__ = ["ASRTask", "EmotionTask", "SpeakerIdTask", "NoiseRobustASRTask"]
