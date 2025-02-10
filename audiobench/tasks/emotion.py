"""Speech emotion recognition evaluation task."""

import logging
from typing import Any, Dict, List, Optional

import numpy as np

from audiobench.tasks.base import BaseTask
from audiobench.metrics.classification import compute_classification_metrics
from audiobench.registry import TaskRegistry
from audiobench.utils.audio import load_audio

logger = logging.getLogger(__name__)

# Standard 4-class emotion set used across most benchmarks
EMOTION_LABELS = ["neutral", "happy", "sad", "angry"]

IEMOCAP_LABEL_MAP = {
    "neu": "neutral",
    "hap": "happy",
    "exc": "happy",  # excited -> happy (common grouping)
    "sad": "sad",
    "ang": "angry",
    "fru": "angry",  # frustrated -> angry
}


@TaskRegistry.register("emotion")
class EmotionTask(BaseTask):
    """Speech emotion recognition task.

    Uses the IEMOCAP or MELD dataset by default. Measures accuracy and
    macro-F1 across the 4 standard emotion classes.
    """

    task_name = "emotion"
    description = "Speech emotion recognition — accuracy and macro-F1"

    EMOTION_PROMPT = (
        "Listen to the speech and classify the speaker's emotion. "
        "Answer with exactly one of: neutral, happy, sad, angry."
    )

    def __init__(
        self,
        dataset_name: str = "iemocap",
        split: str = "test",
        max_samples: Optional[int] = None,
        sample_rate: int = 16000,
    ):
        super().__init__(split=split, max_samples=max_samples)
        self.dataset_name = dataset_name
        self.sample_rate = sample_rate
        self._dataset_cache = None

    def load_dataset(self) -> List[Dict[str, Any]]:
        if self._dataset_cache is not None:
            return self._dataset_cache

        try:
            from datasets import load_dataset as hf_load
        except ImportError:
            raise ImportError("Install `datasets`: pip install datasets")

        logger.info(f"Loading {self.dataset_name}...")

        if self.dataset_name == "iemocap":
            ds = hf_load("Zahra99/IEMOCAP_Audio", split=self.split, trust_remote_code=True)
        elif self.dataset_name == "meld":
            ds = hf_load("declare-lab/MELD", split=self.split, trust_remote_code=True)
        else:
            ds = hf_load(self.dataset_name, split=self.split, trust_remote_code=True)

        samples = []
        for item in ds:
            if self.max_samples and len(samples) >= self.max_samples:
                break

            audio = item.get("audio", {})
            raw_label = item.get("label", item.get("emotion", "neutral"))

            # Map to canonical label
            if isinstance(raw_label, int):
                label = EMOTION_LABELS[raw_label % len(EMOTION_LABELS)]
            else:
                label = IEMOCAP_LABEL_MAP.get(str(raw_label).lower(), str(raw_label).lower())

            if label not in EMOTION_LABELS:
                continue  # skip unsupported classes

            samples.append({
                "audio_array": np.array(audio.get("array", []), dtype=np.float32),
                "sample_rate": audio.get("sampling_rate", self.sample_rate),
                "reference": label,
                "audio_path": audio.get("path", ""),
            })

        self._dataset_cache = samples
        logger.info(f"Loaded {len(samples)} samples (filtered to 4 classes)")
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
        return self.EMOTION_PROMPT

    def compute_metrics(
        self, predictions: List[str], references: List[str]
    ) -> Dict[str, float]:
        # Normalize predictions to the closest valid label
        normalized_preds = []
        for pred in predictions:
            pred_lower = pred.lower().strip()
            matched = next(
                (lbl for lbl in EMOTION_LABELS if lbl in pred_lower), "neutral"
            )
            normalized_preds.append(matched)

        return compute_classification_metrics(
            normalized_preds, references, labels=EMOTION_LABELS
        )
