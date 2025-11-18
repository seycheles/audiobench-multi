"""OpenAI Whisper backend for AudioBench-Multi."""

import logging
from typing import Any, Optional

import numpy as np

from audiobench.models.base import BaseAudioLM
from audiobench.registry import ModelRegistry

logger = logging.getLogger(__name__)


@ModelRegistry.register("whisper-base")
class WhisperBaseModel(BaseAudioLM):
    model_name = "whisper-base"

    def __init__(self, device: str = "cpu", language: str = "en"):
        super().__init__(device=device)
        self.language = language
        self._whisper = None

    @property
    def whisper(self):
        if self._whisper is None:
            try:
                import whisper
            except ImportError:
                raise ImportError(
                    "Install openai-whisper: pip install openai-whisper"
                )
            logger.info(f"Loading Whisper base on {self.device}...")
            self._whisper = whisper.load_model("base", device=self.device)
            self._loaded = True
        return self._whisper

    def generate(self, audio: np.ndarray, prompt: str, **kwargs) -> str:
        result = self.whisper.transcribe(
            audio,
            language=self.language,
            task="transcribe",
            fp16=(self.device != "cpu"),
        )
        return result.get("text", "").strip()


@ModelRegistry.register("whisper-large-v3")
class WhisperLargeV3Model(WhisperBaseModel):
    model_name = "whisper-large-v3"

    @property
    def whisper(self):
        if self._whisper is None:
            try:
                import whisper
            except ImportError:
                raise ImportError("Install openai-whisper: pip install openai-whisper")
            logger.info(f"Loading Whisper large-v3 on {self.device}...")
            self._whisper = whisper.load_model("large-v3", device=self.device)
            self._loaded = True
        return self._whisper


# Alias for convenience
WhisperModel = WhisperBaseModel


# Note: Whisper model loading is not thread-safe due to the global model cache.
# If running multiple tasks in parallel threads, instantiate separate model objects.
