"""Noise robustness evaluation task for ASR."""

import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from audiobench.tasks.asr import ASRTask
from audiobench.registry import TaskRegistry
from audiobench.utils.audio import add_noise

logger = logging.getLogger(__name__)

# SNR levels to evaluate (dB). Higher = less noise
DEFAULT_SNR_LEVELS = [20, 10, 5, 0, -5]

NOISE_TYPES = ["white", "babble", "music"]


@TaskRegistry.register("noise_robust_asr")
class NoiseRobustASRTask(ASRTask):
    """ASR evaluation under various noise conditions.

    Evaluates WER at multiple SNR levels and noise types, giving
    a profile of how robustly a model handles degraded speech.

    Args:
        snr_levels: List of SNR (dB) values to evaluate at.
        noise_types: List of noise types to apply ("white", "babble", "music").
        dataset_name: Dataset to use (same as ASRTask).
    """

    task_name = "noise_robust_asr"
    description = "ASR under controlled noise conditions — WER vs SNR profile"

    def __init__(
        self,
        snr_levels: Optional[List[float]] = None,
        noise_types: Optional[List[str]] = None,
        dataset_name: str = "librispeech-test-clean",
        split: str = "test",
        max_samples: Optional[int] = 200,
        sample_rate: int = 16000,
        seed: int = 42,
    ):
        super().__init__(
            dataset_name=dataset_name,
            split=split,
            max_samples=max_samples,
            sample_rate=sample_rate,
        )
        self.snr_levels = snr_levels or DEFAULT_SNR_LEVELS
        self.noise_types = noise_types or NOISE_TYPES
        self.seed = seed
        self._rng = np.random.default_rng(seed)

    def preprocess_audio(self, sample: Dict[str, Any]) -> np.ndarray:
        """Return clean audio (noise is applied per-condition in evaluate_conditions)."""
        return super().preprocess_audio(sample)

    def evaluate_conditions(self, model, dataset: List[Dict]) -> Dict[str, float]:
        """Run evaluation across all noise conditions.

        Returns a flat dict like:
            {"wer_white_snr20": 0.08, "wer_white_snr10": 0.14, ...}
        """
        from audiobench.metrics.wer import compute_wer
        from audiobench.utils.text import normalize_text

        results = {}

        for noise_type in self.noise_types:
            for snr in self.snr_levels:
                condition_key = f"wer_{noise_type}_snr{snr:+.0f}".replace("+", "")
                predictions = []
                references = []

                for sample in dataset:
                    clean_audio = self.preprocess_audio(sample)
                    noisy_audio = add_noise(
                        clean_audio,
                        noise_type=noise_type,
                        snr_db=snr,
                        rng=self._rng,
                    )
                    noisy_sample = {**sample, "audio_array": noisy_audio, "sample_rate": self.sample_rate}
                    prompt = self.get_prompt(sample)
                    pred = model.generate(noisy_audio, prompt)
                    predictions.append(normalize_text(pred))
                    references.append(normalize_text(sample["reference"]))

                wer = compute_wer(predictions, references)
                results[condition_key] = wer
                logger.debug(f"{condition_key}: WER={wer:.4f}")

        return results

    def compute_metrics(
        self, predictions: List[str], references: List[str]
    ) -> Dict[str, float]:
        # Fall back to regular WER for simple evaluation
        return super().compute_metrics(predictions, references)
