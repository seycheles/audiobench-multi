"""Generic HuggingFace speech language model backend."""

import logging
from typing import Any, Dict, Optional

import numpy as np
import torch

from audiobench.models.base import BaseAudioLM
from audiobench.registry import ModelRegistry

logger = logging.getLogger(__name__)


class HuggingFaceSpeechLM(BaseAudioLM):
    """Backend for HuggingFace-hosted speech/audio language models.

    Supports models that follow the audio-conditional generation pattern,
    including Qwen-Audio, SALMONN, and similar architectures.

    Args:
        model_id: HuggingFace model ID (e.g. "Qwen/Qwen-Audio-Chat").
        processor_id: HuggingFace processor ID. Defaults to model_id.
        max_new_tokens: Maximum tokens to generate per sample.
        generation_kwargs: Extra kwargs passed to model.generate().
    """

    def __init__(
        self,
        model_id: str,
        device: str = "cpu",
        processor_id: Optional[str] = None,
        max_new_tokens: int = 256,
        torch_dtype: Optional[torch.dtype] = None,
        generation_kwargs: Optional[Dict] = None,
    ):
        super().__init__(device=device)
        self.model_id = model_id
        self.processor_id = processor_id or model_id
        self.max_new_tokens = max_new_tokens
        self.torch_dtype = torch_dtype or (
            torch.bfloat16 if device != "cpu" else torch.float32
        )
        self.generation_kwargs = generation_kwargs or {}

        self._model = None
        self._processor = None

    @property
    def model(self):
        if self._model is None:
            self._load()
        return self._model

    @property
    def processor(self):
        if self._processor is None:
            self._load()
        return self._processor

    def _load(self):
        from transformers import AutoModelForCausalLM, AutoProcessor

        logger.info(f"Loading {self.model_id} on {self.device}...")
        self._processor = AutoProcessor.from_pretrained(
            self.processor_id, trust_remote_code=True
        )
        self._model = AutoModelForCausalLM.from_pretrained(
            self.model_id,
            device_map=self.device,
            torch_dtype=self.torch_dtype,
            trust_remote_code=True,
        )
        self._model.eval()
        self._loaded = True
        logger.info("Model loaded.")

    def generate(self, audio: np.ndarray, prompt: str, **kwargs) -> str:
        import torch

        inputs = self.processor(
            audio=audio,
            text=prompt,
            return_tensors="pt",
            sampling_rate=16000,
        ).to(self.device)

        with torch.no_grad():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                **{**self.generation_kwargs, **kwargs},
            )

        # Decode only the newly generated tokens
        input_len = inputs["input_ids"].shape[-1]
        new_tokens = output_ids[0, input_len:]
        return self.processor.decode(new_tokens, skip_special_tokens=True).strip()


@ModelRegistry.register("qwen-audio")
class QwenAudioModel(HuggingFaceSpeechLM):
    def __init__(self, device: str = "cpu"):
        super().__init__(model_id="Qwen/Qwen-Audio-Chat", device=device)


@ModelRegistry.register("salmonn-7b")
class SalmonnModel(HuggingFaceSpeechLM):
    def __init__(self, device: str = "cpu"):
        super().__init__(
            model_id="tsinghua-ee/SALMONN-7B",
            device=device,
            max_new_tokens=200,
        )
