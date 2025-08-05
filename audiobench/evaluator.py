"""Core evaluator for AudioBench-Multi."""

import json
import logging
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import torch

from audiobench.registry import TaskRegistry, ModelRegistry

logger = logging.getLogger(__name__)


class Evaluator:
    """Orchestrates evaluation of audio LLMs across benchmark tasks.

    Args:
        model_name: Registered model identifier.
        tasks: List of task names to evaluate. If None, runs all registered tasks.
        batch_size: Number of samples per inference batch.
        device: Device for model inference (e.g. "cuda", "cpu").
        output_dir: Directory to save predictions and results.
        cache_audio: Whether to cache preprocessed audio features in memory.
    """

    def __init__(
        self,
        model_name: str,
        tasks: Optional[List[str]] = None,
        batch_size: int = 8,
        device: Optional[str] = None,
        output_dir: Optional[str] = None,
        cache_audio: bool = True,
    ):
        self.model_name = model_name
        self.task_names = tasks
        self.batch_size = batch_size
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.output_dir = Path(output_dir) if output_dir else None
        self.cache_audio = cache_audio

        self._model = None
        self._audio_cache: Dict[str, Any] = {}

    @property
    def model(self):
        if self._model is None:
            logger.info(f"Loading model: {self.model_name}")
            self._model = ModelRegistry.get(self.model_name)(device=self.device)
        return self._model

    def run(self, verbose: bool = True) -> Dict[str, Dict]:
        """Run evaluation across all specified tasks.

        Returns:
            Dict mapping task name -> result dict with metrics and metadata.
        """
        tasks_to_run = self.task_names or TaskRegistry.list_tasks()
        # TODO: support running tasks sequentially across multiple datasets
        if not tasks_to_run:
            raise RuntimeError("No tasks registered or specified.")

        results = {}
        for task_name in tasks_to_run:
            logger.info(f"Running task: {task_name}")
            task_cls = TaskRegistry.get(task_name)
            task = task_cls()

            start_time = time.time()
            task_results = self._run_task(task)
            elapsed = time.time() - start_time

            task_results["_meta"] = {
                "task": task_name,
                "model": self.model_name,
                "elapsed_sec": round(elapsed, 2),
                "n_samples": task_results.get("n_samples", 0),
            }
            results[task_name] = task_results

            if verbose:
                self._print_task_results(task_name, task_results)

        if self.output_dir:
            self._save_results(results)

        return results

    def _run_task(self, task) -> Dict:
        """Run a single task and compute metrics."""
        dataset = task.load_dataset()
        predictions = []
        references = []

        for i in range(0, len(dataset), self.batch_size):
            batch = dataset[i : i + self.batch_size]
            batch_preds = self._infer_batch(task, batch)
            predictions.extend(batch_preds)
            references.extend([sample["reference"] for sample in batch])

        metrics = task.compute_metrics(predictions, references)
        metrics["n_samples"] = len(dataset)
        return metrics

    def _infer_batch(self, task, batch: List[Dict]) -> List[str]:
        """Run model inference on a batch of samples."""
        results = []
        for sample in batch:
            # Use audio_path as cache key; fall back to object id
            cache_key = sample.get("audio_path", str(id(sample)))

            if self.cache_audio and cache_key in self._audio_cache:
                audio_input = self._audio_cache[cache_key]
            else:
                audio_input = task.preprocess_audio(sample)
                if self.cache_audio:
                    self._audio_cache[cache_key] = audio_input

            prompt = task.get_prompt(sample)
            pred = self.model.generate(audio_input, prompt)
            results.append(pred)

        return results

    def _print_task_results(self, task_name: str, results: Dict):
        print(f"\n{'='*50}")
        print(f"  Task:    {task_name}")
        print(f"  Samples: {results.get('n_samples', 'N/A')}")
        for key, val in results.items():
            if not key.startswith("_") and key != "n_samples":
                if isinstance(val, float):
                    print(f"  {key}: {val:.4f}")
                else:
                    print(f"  {key}: {val}")
        meta = results.get("_meta", {})
        print(f"  Time:    {meta.get('elapsed_sec', 'N/A')}s")

    def _save_results(self, results: Dict):
        """Save results to JSON and a CSV summary."""
        self.output_dir.mkdir(parents=True, exist_ok=True)

        output_file = self.output_dir / "results.json"
        with open(output_file, "w") as f:
            clean = {}
            for task, res in results.items():
                clean[task] = {
                    k: v for k, v in res.items()
                    if isinstance(v, (str, int, float, list, dict, bool))
                }
            json.dump(clean, f, indent=2)

        csv_file = self.output_dir / "summary.csv"
        with open(csv_file, "w") as f:
            f.write("task,model,n_samples,elapsed_sec\n")
            for task, res in results.items():
                meta = res.get("_meta", {})
                f.write(
                    f"{task},{meta.get('model','')},{meta.get('n_samples','')},{meta.get('elapsed_sec','')}\n"
                )

        logger.info(f"Results saved to {self.output_dir} (JSON + CSV)")

    def clear_cache(self):
        """Clear the audio cache to free memory."""
        self._audio_cache.clear()
