#!/usr/bin/env python3
"""Run AudioBench-Multi evaluation from the command line."""

import logging
import sys
from pathlib import Path

import click
import yaml

# Add project root to path when running as script
sys.path.insert(0, str(Path(__file__).parent.parent))

from audiobench import Evaluator
import audiobench.tasks  # noqa: F401 — registers tasks
import audiobench.models  # noqa: F401 — registers models

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)


@click.command()
@click.option(
    "--model",
    "-m",
    required=True,
    help="Model name (e.g. 'whisper-base', 'qwen-audio')",
)
@click.option(
    "--task",
    "-t",
    multiple=True,
    help="Task(s) to run. Omit to run all registered tasks.",
)
@click.option(
    "--batch-size",
    "-b",
    default=8,
    show_default=True,
    help="Inference batch size.",
)
@click.option(
    "--device",
    "-d",
    default=None,
    help="Device to use ('cuda', 'cpu', 'mps'). Auto-detected if omitted.",
)
@click.option(
    "--output-dir",
    "-o",
    default=None,
    help="Directory to write results JSON and CSV.",
)
@click.option(
    "--config",
    "-c",
    default=None,
    help="Path to YAML config file. CLI flags override config values.",
)
@click.option(
    "--no-cache",
    is_flag=True,
    default=False,
    help="Disable audio feature caching.",
)
def main(model, task, batch_size, device, output_dir, config, no_cache):
    """AudioBench-Multi: evaluate audio/speech language models across benchmark tasks."""

    # Load config if provided
    cfg = {}
    if config:
        with open(config) as f:
            cfg = yaml.safe_load(f) or {}

    # CLI takes priority over config
    model = model or cfg.get("model")
    tasks = list(task) or cfg.get("tasks")
    batch_size = batch_size or cfg.get("batch_size", 8)
    device = device or cfg.get("device")
    output_dir = output_dir or cfg.get("output_dir")

    if not model:
        click.echo("Error: --model is required", err=True)
        sys.exit(1)

    click.echo(f"Model:  {model}")
    click.echo(f"Tasks:  {tasks or '(all registered)'}")
    click.echo(f"Device: {device or 'auto'}")
    click.echo("")

    evaluator = Evaluator(
        model_name=model,
        tasks=tasks if tasks else None,
        batch_size=batch_size,
        device=device,
        output_dir=output_dir,
        cache_audio=not no_cache,
    )

    results = evaluator.run(verbose=True)

    # Print final summary
    click.echo("\n" + "=" * 50)
    click.echo("SUMMARY")
    click.echo("=" * 50)
    for task_name, res in results.items():
        meta = res.get("_meta", {})
        score_str = ", ".join(
            f"{k}={v:.4f}" for k, v in res.items()
            if not k.startswith("_") and k != "n_samples" and isinstance(v, float)
        )
        click.echo(f"  {task_name:25s}  {score_str}")


if __name__ == "__main__":
    main()
