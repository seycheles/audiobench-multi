"""Text normalization utilities for ASR evaluation."""

import re
import unicodedata


# Common English contractions to expand before scoring
_CONTRACTIONS = {
    "can't": "cannot",
    "won't": "will not",
    "n't": " not",
    "'re": " are",
    "'ve": " have",
    "'ll": " will",
    "'d": " would",
    "'m": " am",
}

# Words that are typically removed in standard WER normalization
_FILLER_WORDS = {"um", "uh", "hmm", "mm", "hm", "ah"}


def normalize_text(
    text: str,
    lowercase: bool = True,
    remove_punctuation: bool = True,
    expand_contractions: bool = True,
    remove_fillers: bool = False,
) -> str:
    """Normalize text for WER/CER evaluation.

    Applies the following transformations in order:
    1. Unicode normalization (NFKC)
    2. Contraction expansion (optional)
    3. Lowercase
    4. Punctuation removal (optional)
    5. Filler word removal (optional)
    6. Whitespace collapsing

    Args:
        text: Input text string.
        lowercase: Convert to lowercase.
        remove_punctuation: Strip punctuation marks.
        expand_contractions: Expand contractions (e.g. "can't" -> "cannot").
        remove_fillers: Remove common filler words ("um", "uh", etc.).

    Returns:
        Normalized text string.
    """
    # Unicode normalization
    text = unicodedata.normalize("NFKC", text)

    if expand_contractions:
        for contraction, expansion in _CONTRACTIONS.items():
            text = text.replace(contraction, expansion)

    if lowercase:
        text = text.lower()

    if remove_punctuation:
        # Keep only alphanumeric and spaces
        text = re.sub(r"[^\w\s]", " ", text)
        text = re.sub(r"_", " ", text)  # treat underscores as spaces

    if remove_fillers:
        words = text.split()
        words = [w for w in words if w not in _FILLER_WORDS]
        text = " ".join(words)

    # Collapse multiple whitespace
    text = " ".join(text.split())

    return text.strip()


def normalize_locale(text: str, locale: str = "en") -> str:
    """Apply locale-specific normalization.

    Currently supports:
        - "en": English normalization (same as normalize_text defaults)
        - "zh": Chinese — removes whitespace between characters

    Args:
        text: Input text.
        locale: Language code.

    Returns:
        Normalized text.
    """
    if locale == "zh":
        # Chinese text: remove all spaces (they're not meaningful between characters)
        text = unicodedata.normalize("NFKC", text)
        text = re.sub(r"\s+", "", text)
        return text

    # Default: English normalization (handles most test languages)
    return normalize_text(text)
