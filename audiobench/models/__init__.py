"""Model backends for AudioBench-Multi."""

from audiobench.models.whisper import WhisperModel
from audiobench.models.speech_llm import HuggingFaceSpeechLM

__all__ = ["WhisperModel", "HuggingFaceSpeechLM"]
