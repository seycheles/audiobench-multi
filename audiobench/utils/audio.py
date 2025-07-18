"""Audio loading and preprocessing utilities."""

import logging
from pathlib import Path
from typing import Optional, Union

import numpy as np

logger = logging.getLogger(__name__)

# Default sample rate used throughout
DEFAULT_SR = 16000


def load_audio(
    source: Union[str, Path, np.ndarray],
    target_sr: int = DEFAULT_SR,
    src_sr: Optional[int] = None,
    mono: bool = True,
) -> np.ndarray:
    """Load audio from a file path or resample an existing array.

    Args:
        source: File path (str or Path) or pre-loaded numpy array.
        target_sr: Desired sample rate for the output.
        src_sr: Source sample rate (only used when source is an array).
        mono: Whether to convert to mono.

    Returns:
        Float32 numpy array, shape (n_samples,).
    """
    if isinstance(source, (str, Path)):
        try:
            import soundfile as sf
            audio, sr = sf.read(str(source), dtype="float32", always_2d=True)
        except Exception:
            # fall back to librosa
            try:
                import librosa
                audio, sr = librosa.load(str(source), sr=None, mono=False)
                if audio.ndim == 1:
                    audio = audio[np.newaxis, :]
            except ImportError:
                raise ImportError(
                    "Install soundfile or librosa for audio loading: "
                    "pip install soundfile librosa"
                )

        if mono and audio.shape[1] > 1:
            audio = audio.mean(axis=1, keepdims=True)
        audio = audio[:, 0]  # (n_samples,)
    else:
        audio = np.asarray(source, dtype=np.float32)
        if audio.ndim == 2:
            audio = audio.mean(axis=0) if mono else audio[0]
        sr = src_sr or target_sr

    if sr != target_sr:
        audio = _resample(audio, sr, target_sr)

    return audio.astype(np.float32)


def _resample(audio: np.ndarray, src_sr: int, target_sr: int) -> np.ndarray:
    """Resample audio using scipy or librosa."""
    try:
        from scipy.signal import resample_poly
        from math import gcd
        g = gcd(target_sr, src_sr)
        return resample_poly(audio, target_sr // g, src_sr // g).astype(np.float32)
    except ImportError:
        pass

    try:
        import librosa
        return librosa.resample(audio, orig_sr=src_sr, target_sr=target_sr)
    except ImportError:
        raise ImportError("Install scipy or librosa for resampling.")


def pad_or_trim(
    audio: np.ndarray,
    max_length: int,
    pad_value: float = 0.0,
) -> np.ndarray:
    """Pad or trim a 1D audio array to exactly max_length samples.

    Args:
        audio: 1D float32 array.
        max_length: Target length in samples.
        pad_value: Value used for padding.

    Returns:
        1D float32 array of length max_length.
    """
    if len(audio) >= max_length:
        return audio[:max_length]
    pad_width = max_length - len(audio)
    return np.pad(audio, (0, pad_width), constant_values=pad_value)


def add_noise(
    audio: np.ndarray,
    noise_type: str = "white",
    snr_db: float = 10.0,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Add noise to an audio signal at a specified SNR level.

    Args:
        audio: Clean audio signal as float32 array.
        noise_type: Type of noise ("white", "babble", "music").
                    Only "white" is fully implemented; others use white noise as a proxy.
        snr_db: Target signal-to-noise ratio in decibels.
        rng: Random number generator for reproducibility.

    Returns:
        Noisy audio as float32 array.
    """
    if rng is None:
        rng = np.random.default_rng()

    signal_power = np.mean(audio ** 2)
    if signal_power == 0:
        return audio.copy()

    if noise_type == "white":
        noise = rng.standard_normal(len(audio)).astype(np.float32)
    elif noise_type in ("babble", "music"):
        # TODO: load actual babble/music noise from a noise dataset
        # For now fall back to shaped noise as proxy
        noise = rng.standard_normal(len(audio)).astype(np.float32)
        if noise_type == "music":
            # Very rough approximation — ideally load actual music noise files
            from scipy.ndimage import uniform_filter1d
            noise = uniform_filter1d(noise, size=32)
    else:
        raise ValueError(f"Unknown noise type: {noise_type!r}")

    noise_power = np.mean(noise ** 2)
    target_noise_power = signal_power / (10 ** (snr_db / 10))
    scaling = np.sqrt(target_noise_power / (noise_power + 1e-9))

    return (audio + scaling * noise).astype(np.float32)


def collate_audio_batch(audios, target_length: int = None):
    """Stack variable-length audio arrays into a padded batch tensor.

    Args:
        audios: List of 1D float32 numpy arrays.
        target_length: Pad/trim to this length. Defaults to max length in batch.

    Returns:
        2D float32 array of shape (batch_size, target_length).
    """
    import numpy as np

    if target_length is None:
        target_length = max(len(a) for a in audios)

    batch = np.zeros((len(audios), target_length), dtype=np.float32)
    for i, audio in enumerate(audios):
        n = min(len(audio), target_length)
        batch[i, :n] = audio[:n]
    return batch
