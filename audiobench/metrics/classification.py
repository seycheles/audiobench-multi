"""Classification metrics: accuracy, precision, recall, F1."""

from typing import Dict, List, Optional


def compute_classification_metrics(
    predictions: List[str],
    references: List[str],
    labels: Optional[List[str]] = None,
    average: str = "macro",
) -> Dict[str, float]:
    """Compute classification metrics for categorical predictions.

    Args:
        predictions: List of predicted label strings.
        references: List of ground-truth label strings.
        labels: Optional explicit label set. If None, inferred from references.
        average: Averaging strategy — "macro" (default) or "micro".

    Returns:
        Dict with keys: accuracy, precision, recall, f1.
    """
    if len(predictions) != len(references):
        raise ValueError("Length mismatch between predictions and references")

    if labels is None:
        labels = sorted(set(references))

    label_set = set(labels)
    n = len(references)

    # Accuracy
    correct = sum(p == r for p, r in zip(predictions, references))
    accuracy = correct / n if n > 0 else 0.0

    if average == "macro":
        # Per-class precision/recall/F1, then average
        precisions, recalls, f1s = [], [], []
        for label in labels:
            tp = sum(p == label and r == label for p, r in zip(predictions, references))
            fp = sum(p == label and r != label for p, r in zip(predictions, references))
            fn = sum(p != label and r == label for p, r in zip(predictions, references))

            prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = (2 * prec * rec) / (prec + rec) if (prec + rec) > 0 else 0.0

            precisions.append(prec)
            recalls.append(rec)
            f1s.append(f1)

        precision = sum(precisions) / len(precisions) if precisions else 0.0
        recall = sum(recalls) / len(recalls) if recalls else 0.0
        f1 = sum(f1s) / len(f1s) if f1s else 0.0

    elif average == "micro":
        tp_total = sum(
            sum(p == label and r == label for p, r in zip(predictions, references))
            for label in labels
        )
        fp_total = sum(
            sum(p == label and r != label for p, r in zip(predictions, references))
            for label in labels
        )
        fn_total = sum(
            sum(p != label and r == label for p, r in zip(predictions, references))
            for label in labels
        )
        precision = tp_total / (tp_total + fp_total) if (tp_total + fp_total) > 0 else 0.0
        recall = tp_total / (tp_total + fn_total) if (tp_total + fn_total) > 0 else 0.0
        f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
    else:
        raise ValueError(f"Unknown average: {average!r}. Use 'macro' or 'micro'.")

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }
