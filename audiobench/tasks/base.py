"""Abstract base class for AudioBench evaluation tasks."""

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional


class BaseTask(ABC):
    """Base class for all audio evaluation tasks.

    Subclasses must implement:
        - load_dataset: returns list of sample dicts
        - preprocess_audio: converts sample to model-ready input
        - get_prompt: returns the text prompt for the model
        - compute_metrics: computes metrics from predictions and references

    Each sample dict must contain at least:
        - "audio_path" or "audio_array": the audio source
        - "reference": expected output (string or label)
    """

    task_name: str = ""
    description: str = ""

    def __init__(self, split: str = "test", max_samples: Optional[int] = None):
        self.split = split
        self.max_samples = max_samples

    @abstractmethod
    def load_dataset(self) -> List[Dict[str, Any]]:
        """Load and return a list of sample dicts."""
        ...

    @abstractmethod
    def preprocess_audio(self, sample: Dict[str, Any]) -> Any:
        """Preprocess audio from a sample dict for model input."""
        ...

    @abstractmethod
    def get_prompt(self, sample: Dict[str, Any]) -> str:
        """Return the text prompt to accompany the audio input."""
        ...

    @abstractmethod
    def compute_metrics(
        self, predictions: List[str], references: List[Any]
    ) -> Dict[str, float]:
        """Compute task-specific metrics from predictions and references."""
        ...

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(task={self.task_name!r}, split={self.split!r})"
