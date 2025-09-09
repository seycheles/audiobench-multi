"""Word Error Rate (WER) and Character Error Rate (CER) metrics."""

from typing import List, Union


def _edit_distance(r: List[str], h: List[str]) -> int:
    """Compute the Levenshtein edit distance between two token sequences."""
    d = list(range(len(h) + 1))
    for i, token_r in enumerate(r, 1):
        prev = d[:]
        d[0] = i
        for j, token_h in enumerate(h, 1):
            d[j] = min(
                prev[j] + 1,      # deletion
                d[j - 1] + 1,     # insertion
                prev[j - 1] + (0 if token_r == token_h else 1),  # substitution
            )
    return d[len(h)]


def compute_wer(
    hypotheses: List[str],
    references: List[str],
    return_details: bool = False,
) -> Union[float, dict]:
    """Compute Word Error Rate (WER) across a list of hypothesis/reference pairs.

    WER = (S + D + I) / N
    where S = substitutions, D = deletions, I = insertions, N = reference length.

    Args:
        hypotheses: List of predicted transcriptions.
        references: List of ground-truth transcriptions.
        return_details: If True, return a dict with error counts in addition to WER.

    Returns:
        WER as a float in [0, ∞) (note: can exceed 1.0 for very bad models).
        If return_details=True, returns {"wer": float, "errors": int, "total_words": int}.
    """
    if len(hypotheses) != len(references):
        raise ValueError(
            f"Length mismatch: {len(hypotheses)} hypotheses vs {len(references)} references"
        )

    total_errors = 0
    total_words = 0

    for hyp, ref in zip(hypotheses, references):
        ref_tokens = ref.split()
        hyp_tokens = hyp.split()

        if len(ref_tokens) == 0:
            # Edge case: skip if reference is empty (no ground truth words)
            total_errors += len(hyp_tokens)
            continue

        total_errors += _edit_distance(ref_tokens, hyp_tokens)
        total_words += len(ref_tokens)

    if total_words == 0:
        wer = 0.0
    else:
        wer = total_errors / total_words

    if return_details:
        return {"wer": wer, "errors": total_errors, "total_words": total_words}
    return wer


def compute_cer(
    hypotheses: List[str],
    references: List[str],
) -> float:
    """Compute Character Error Rate (CER).

    Same as WER but operates on characters instead of words.
    """
    if len(hypotheses) != len(references):
        raise ValueError("Length mismatch between hypotheses and references")

    total_errors = 0
    total_chars = 0

    for hyp, ref in zip(hypotheses, references):
        ref_chars = list(ref.replace(" ", ""))
        hyp_chars = list(hyp.replace(" ", ""))

        if len(ref_chars) == 0:
            total_errors += len(hyp_chars)
            continue

        total_errors += _edit_distance(ref_chars, hyp_chars)
        total_chars += len(ref_chars)

    return total_errors / total_chars if total_chars > 0 else 0.0


def wer_score(hypothesis: str, reference: str) -> float:
    """Convenience wrapper for single-pair WER."""
    return compute_wer([hypothesis], [reference])


def compute_hallucination_score(
    hypothesis: str,
    reference: str,
    threshold: float = 0.5,
) -> float:
    """Rough hallucination score: fraction of hypothesis n-grams not in reference.

    Not a proper hallucination metric — just a quick proxy useful for
    flagging weird model outputs. A proper metric would use a language model.

    Returns a float in [0, 1] where 1 means total hallucination.
    """
    hyp_ngrams = set(zip(*[hypothesis.split()[i:] for i in range(2)]))
    ref_ngrams = set(zip(*[reference.split()[i:] for i in range(2)]))

    if not hyp_ngrams:
        return 0.0

    not_in_ref = len(hyp_ngrams - ref_ngrams)
    return not_in_ref / len(hyp_ngrams)
