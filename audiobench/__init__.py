"""AudioBench-Multi: Speech & Audio LLM Evaluation Suite."""

__version__ = "0.2.0"  # stable

from audiobench.evaluator import Evaluator
from audiobench.registry import TaskRegistry, ModelRegistry

__all__ = ["Evaluator", "TaskRegistry", "ModelRegistry"]
