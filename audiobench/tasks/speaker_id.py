"""Speaker identification evaluation task."""

import logging
from collections import defaultdict
from typing import Any, Dict, List, Optional

import numpy as np

from audiobench.tasks.base import BaseTask
from audiobench.metrics.classification import compute_classification_metrics
from audiobench.registry import TaskRegistry
from audiobench.utils.audio import load_audio

logger = logging.getLogger(__name__)


@TaskRegistry.register("speaker_id")
class SpeakerIdTask(BaseTask):
    """Speaker identification task (closed-set).

    Given an audio clip, the model must identify which speaker from a
    predefined set is talking. Evaluates top-1 accuracy.

    Note: this is a closed-set task — the model is given the list of
    candidate speakers as part of the prompt.
    """

    task_name = "speaker_id"
    description = "Closed-set speaker identification — top-1 accuracy"

    def __init__(
        self,
        dataset_name: str = "voxceleb1",
        split: str = "test",
        max_samples: Optional[int] = None,
        n_speakers: int = 40,
        sample_rate: int = 16000,
    ):
        super().__init__(split=split, max_samples=max_samples)
        self.dataset_name = dataset_name
        self.n_speakers = n_speakers
        self.sample_rate = sample_rate
        self._dataset_cache = None
        self._speaker_list: Optional[List[str]] = None

    def load_dataset(self) -> List[Dict[str, Any]]:
        if self._dataset_cache is not None:
            return self._dataset_cache

        try:
            from datasets import load_dataset as hf_load
        except ImportError:
            raise ImportError("Install `datasets`: pip install datasets")

        logger.info(f"Loading {self.dataset_name} speaker data...")

        ds = hf_load(
            "speechbrain/voxceleb1",
            split=self.split,
            trust_remote_code=True,
        )

        # Collect speakers and build balanced sample set
        speaker_samples = defaultdict(list)
        for item in ds:
            spk = item.get("label_str", item.get("label", "unknown"))
            speaker_samples[spk].append(item)

        # Use top-N most common speakers
        top_speakers = sorted(
            speaker_samples.keys(),
            key=lambda s: len(speaker_samples[s]),
            reverse=True,
        )[: self.n_speakers]

        self._speaker_list = sorted(top_speakers)

        samples = []
        for spk in self._speaker_list:
            for item in speaker_samples[spk]:
                if self.max_samples and len(samples) >= self.max_samples:
                    break
                audio = item.get("audio", {})
                samples.append({
                    "audio_array": np.array(audio.get("array", []), dtype=np.float32),
                    "sample_rate": audio.get("sampling_rate", self.sample_rate),
                    "reference": spk,
                    "audio_path": audio.get("path", ""),
                })
            if self.max_samples and len(samples) >= self.max_samples:
                break

        self._dataset_cache = samples
        logger.info(
            f"Loaded {len(samples)} samples across {len(self._speaker_list)} speakers"
        )
        return samples

    def preprocess_audio(self, sample: Dict[str, Any]) -> np.ndarray:
        if "audio_array" in sample:
            audio = sample["audio_array"]
            src_sr = sample.get("sample_rate", self.sample_rate)
            if src_sr != self.sample_rate:
                audio = load_audio(audio, src_sr=src_sr, target_sr=self.sample_rate)
            return audio
        return load_audio(sample["audio_path"], target_sr=self.sample_rate)

    def get_prompt(self, sample: Dict[str, Any]) -> str:
        if self._speaker_list is None:
            self.load_dataset()
        candidates = ", ".join(self._speaker_list[:20])  # truncate for long lists
        if len(self._speaker_list) > 20:
            candidates += f", ... ({len(self._speaker_list)} total)"
        return (
            f"Identify the speaker in this audio clip. "
            f"Choose from: {candidates}. "
            f"Reply with just the speaker ID."
        )

    def compute_metrics(
        self, predictions: List[str], references: List[str]
    ) -> Dict[str, float]:
        # Simple exact-match after stripping
        preds_clean = [p.strip() for p in predictions]
        correct = sum(p == r for p, r in zip(preds_clean, references))
        accuracy = correct / len(references) if references else 0.0

        return {"accuracy": accuracy}
