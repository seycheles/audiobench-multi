#!/usr/bin/env python3
"""Download and cache benchmark datasets for AudioBench-Multi."""

import sys
from pathlib import Path

import click

sys.path.insert(0, str(Path(__file__).parent.parent))


DATASETS = {
    "librispeech-test-clean": {
        "hf_name": "openslr/librispeech_asr",
        "subset": "test.clean",
        "description": "LibriSpeech test-clean (2.6h, clean read speech)",
    },
    "librispeech-test-other": {
        "hf_name": "openslr/librispeech_asr",
        "subset": "test.other",
        "description": "LibriSpeech test-other (2.9h, noisy read speech)",
    },
    "common-voice-en": {
        "hf_name": "mozilla-foundation/common_voice_11_0",
        "subset": "en",
        "description": "Common Voice 11 English test split",
    },
    "iemocap-emotion": {
        "hf_name": "Zahra99/IEMOCAP_Audio",
        "subset": None,
        "description": "IEMOCAP emotion recognition (5 sessions, 4 classes)",
    },
}


@click.command()
@click.argument("datasets", nargs=-1, metavar="[DATASET ...]")
@click.option(
    "--list",
    "list_only",
    is_flag=True,
    help="List available datasets and exit.",
)
@click.option(
    "--cache-dir",
    default=None,
    help="Directory to store downloaded data (defaults to HF cache).",
)
@click.option(
    "--all",
    "download_all",
    is_flag=True,
    help="Download all available datasets.",
)
def main(datasets, list_only, cache_dir, download_all):
    """Download AudioBench-Multi datasets to local cache.

    Examples:
        python download_data.py librispeech-test-clean
        python download_data.py --all
        python download_data.py --list
    """
    if list_only:
        click.echo("Available datasets:\n")
        for name, info in DATASETS.items():
            click.echo(f"  {name:<30} {info['description']}")
        return

    if download_all:
        datasets = list(DATASETS.keys())
    elif not datasets:
        click.echo("No datasets specified. Use --list to see available datasets.", err=True)
        sys.exit(1)

    try:
        from datasets import load_dataset
    except ImportError:
        click.echo("Install datasets: pip install datasets", err=True)
        sys.exit(1)

    kwargs = {}
    if cache_dir:
        kwargs["cache_dir"] = cache_dir

    for name in datasets:
        if name not in DATASETS:
            click.echo(f"Unknown dataset: {name!r}. Use --list to see options.", err=True)
            continue

        info = DATASETS[name]
        click.echo(f"Downloading {name}...")
        try:
            if info["subset"]:
                ds = load_dataset(
                    info["hf_name"], info["subset"], trust_remote_code=True, **kwargs
                )
            else:
                ds = load_dataset(info["hf_name"], trust_remote_code=True, **kwargs)
            click.echo(f"  OK — {ds}")
        except Exception as e:
            click.echo(f"  FAILED: {e}", err=True)


if __name__ == "__main__":
    main()
