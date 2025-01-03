"""Abstract base class for audio language model backends."""

from abc import ABC, abstractmethod
from typing import Any, List, Optional


class BaseAudioLM(ABC):
    """Base class for audio LM backends.

    All model backends must implement `generate`, which takes an audio
    input (numpy array) and a text prompt and returns a string.
    """

    model_name: str = ""

    def __init__(self, device: str = "cpu"):
        self.device = device
        self._loaded = False

    @abstractmethod
    def generate(self, audio: Any, prompt: str, **kwargs) -> str:
        """Generate a text response given audio input and a text prompt.

        Args:
            audio: Audio input as a numpy float32 array (mono, target sample rate).
            prompt: Instruction or question to accompany the audio.
            **kwargs: Additional generation parameters.

        Returns:
            The model's text output.
        """
        ...

    def generate_batch(self, audios: List[Any], prompts: List[str], **kwargs) -> List[str]:
        """Generate responses for a batch of (audio, prompt) pairs.

        Default implementation calls generate() sequentially.
        Override for true batch inference.
        """
        return [self.generate(a, p, **kwargs) for a, p in zip(audios, prompts)]

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(device={self.device!r})"
