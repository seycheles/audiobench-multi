"""Automatic Speech Recognition evaluation task."""

import logging
from typing import Any, Dict, List, Optional

import numpy as np

from audiobench.tasks.base import BaseTask
from audiobench.metrics.wer import compute_wer, compute_cer
from audiobench.registry import TaskRegistry
from audiobench.utils.audio import load_audio, pad_or_trim
from audiobench.utils.text import normalize_text

logger = logging.getLogger(__name__)

SUPPORTED_DATASETS = {
    "librispeech-test-clean": "openslr/librispeech_asr",
    "librispeech-test-other": "openslr/librispeech_asr",
    "common-voice-en": "mozilla-foundation/common_voice_11_0",
}


@TaskRegistry.register("asr")
class ASRTask(BaseTask):
    """ASR evaluation task using Word Error Rate (WER) and Character Error Rate (CER).

    Args:
        dataset_name: Which dataset to evaluate on.
        split: Dataset split to use ("test", "validation", etc.).
        max_samples: Cap the number of samples evaluated.
        normalize: Whether to apply text normalization before scoring.
    """

    task_name = "asr"
    description = "Automatic Speech Recognition — measures WER and CER"

    def __init__(
        self,
        dataset_name: str = "librispeech-test-clean",
        split: str = "test",
        max_samples: Optional[int] = None,
        normalize: bool = True,
        sample_rate: int = 16000,
    ):
        super().__init__(split=split, max_samples=max_samples)
        self.dataset_name = dataset_name
        self.normalize = normalize
        self.sample_rate = sample_rate
        self._dataset_cache = None

    def load_dataset(self) -> List[Dict[str, Any]]:
        if self._dataset_cache is not None:
            return self._dataset_cache

        try:
            from datasets import load_dataset as hf_load
        except ImportError:
            raise ImportError("Install `datasets` to use ASRTask: pip install datasets")

        logger.info(f"Loading {self.dataset_name} ({self.split})...")
        hf_name = SUPPORTED_DATASETS.get(self.dataset_name, self.dataset_name)

        if "librispeech" in self.dataset_name:
            subset = "test.clean" if "clean" in self.dataset_name else "test.other"
            ds = hf_load(hf_name, subset, split=self.split, trust_remote_code=True)
        elif "common-voice" in self.dataset_name:
            ds = hf_load(hf_name, "en", split=self.split, trust_remote_code=True)
        else:
            ds = hf_load(hf_name, split=self.split, trust_remote_code=True)

        samples = []
        for item in ds:
            if self.max_samples and len(samples) >= self.max_samples:
                break

            audio = item.get("audio", {})
            samples.append({
                "audio_array": np.array(audio.get("array", []), dtype=np.float32),
                "sample_rate": audio.get("sampling_rate", self.sample_rate),
                "reference": item.get("text", item.get("sentence", "")),
                "audio_path": audio.get("path", ""),
            })

        self._dataset_cache = samples
        logger.info(f"Loaded {len(samples)} samples")
        return samples

    def preprocess_audio(self, sample: Dict[str, Any]) -> np.ndarray:
        """Return audio as a float32 numpy array at the target sample rate."""
        if "audio_array" in sample:
            audio = sample["audio_array"]
            src_sr = sample.get("sample_rate", self.sample_rate)
            if src_sr != self.sample_rate:
                audio = load_audio(audio, src_sr=src_sr, target_sr=self.sample_rate)
        else:
            audio = load_audio(sample["audio_path"], target_sr=self.sample_rate)

        return pad_or_trim(audio, max_length=30 * self.sample_rate)

    def get_prompt(self, sample: Dict[str, Any]) -> str:
        return "Transcribe the speech in the audio."

    def compute_metrics(
        self, predictions: List[str], references: List[str]
    ) -> Dict[str, float]:
        if self.normalize:
            predictions = [normalize_text(p) for p in predictions]
            references = [normalize_text(r) for r in references]

        wer = compute_wer(predictions, references)
        cer = compute_cer(predictions, references)

        return {
            "wer": wer,
            "cer": cer,
        }
