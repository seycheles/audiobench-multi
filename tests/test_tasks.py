"""Tests for task interfaces and registry."""

import numpy as np
import pytest

from audiobench.registry import TaskRegistry, ModelRegistry
from audiobench.tasks.base import BaseTask
import audiobench.tasks  # noqa: F401 — register tasks


class MockTask(BaseTask):
    task_name = "mock"

    def load_dataset(self):
        return [
            {"audio_array": np.zeros(16000), "sample_rate": 16000, "reference": "hello"},
            {"audio_array": np.zeros(16000), "sample_rate": 16000, "reference": "world"},
        ]

    def preprocess_audio(self, sample):
        return sample["audio_array"]

    def get_prompt(self, sample):
        return "Transcribe."

    def compute_metrics(self, predictions, references):
        from audiobench.metrics.wer import compute_wer
        return {"wer": compute_wer(predictions, references)}


class TestRegistry:
    def test_task_registration(self):
        assert "asr" in TaskRegistry
        assert "emotion" in TaskRegistry
        assert "speaker_id" in TaskRegistry
        assert "noise_robust_asr" in TaskRegistry

    def test_model_registration(self):
        assert "whisper-base" in ModelRegistry
        assert "whisper-large-v3" in ModelRegistry

    def test_get_task(self):
        task_cls = TaskRegistry.get("asr")
        assert issubclass(task_cls, BaseTask)

    def test_get_unknown_raises(self):
        with pytest.raises(KeyError):
            TaskRegistry.get("nonexistent_task_xyz")


class TestMockTask:
    def test_load_dataset(self):
        task = MockTask()
        ds = task.load_dataset()
        assert len(ds) == 2
        assert "reference" in ds[0]

    def test_preprocess_audio(self):
        task = MockTask()
        ds = task.load_dataset()
        audio = task.preprocess_audio(ds[0])
        assert isinstance(audio, np.ndarray)

    def test_get_prompt(self):
        task = MockTask()
        ds = task.load_dataset()
        prompt = task.get_prompt(ds[0])
        assert isinstance(prompt, str)
        assert len(prompt) > 0

    def test_compute_metrics(self):
        task = MockTask()
        result = task.compute_metrics(["hello", "world"], ["hello", "world"])
        assert "wer" in result
        assert result["wer"] == 0.0


class TestASRTask:
    def test_repr(self):
        from audiobench.tasks.asr import ASRTask
        task = ASRTask()
        assert "asr" in repr(task).lower()

    def test_default_prompt(self):
        from audiobench.tasks.asr import ASRTask
        task = ASRTask()
        sample = {"audio_array": np.zeros(16000), "sample_rate": 16000, "reference": "test"}
        prompt = task.get_prompt(sample)
        assert "transcribe" in prompt.lower()
