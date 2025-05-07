"""Tests for audiobench metrics."""

import pytest

from audiobench.metrics.wer import compute_wer, compute_cer
from audiobench.metrics.classification import compute_classification_metrics


class TestWER:
    def test_perfect_match(self):
        hyps = ["hello world", "test sentence"]
        refs = ["hello world", "test sentence"]
        assert compute_wer(hyps, refs) == 0.0

    def test_single_substitution(self):
        # "hello world" vs "hello earth" — 1 sub / 2 words = 0.5
        wer = compute_wer(["hello earth"], ["hello world"])
        assert abs(wer - 0.5) < 1e-6

    def test_empty_hypothesis(self):
        # 2 deletions / 2 words = 1.0
        wer = compute_wer([""], ["hello world"])
        assert abs(wer - 1.0) < 1e-6

    def test_completely_wrong(self):
        # Worst case: all substitutions
        wer = compute_wer(["foo bar baz"], ["one two three"])
        assert abs(wer - 1.0) < 1e-6

    def test_length_mismatch_raises(self):
        with pytest.raises(ValueError):
            compute_wer(["a", "b"], ["a"])

    def test_return_details(self):
        result = compute_wer(["hello earth"], ["hello world"], return_details=True)
        assert isinstance(result, dict)
        assert "wer" in result
        assert "errors" in result

    def test_empty_reference(self):
        # Empty reference should not crash
        wer = compute_wer(["hello"], [""])
        assert wer >= 0


class TestCER:
    def test_perfect_match(self):
        assert compute_cer(["abc"], ["abc"]) == 0.0

    def test_single_substitution(self):
        # "abc" vs "axc" — 1 sub / 3 chars = 0.333...
        cer = compute_cer(["axc"], ["abc"])
        assert abs(cer - 1 / 3) < 1e-6

    def test_empty_hypothesis(self):
        cer = compute_cer([""], ["abc"])
        assert abs(cer - 1.0) < 1e-6


class TestClassificationMetrics:
    def test_perfect_accuracy(self):
        preds = ["a", "b", "c"]
        refs = ["a", "b", "c"]
        result = compute_classification_metrics(preds, refs)
        assert result["accuracy"] == 1.0
        assert result["f1"] == 1.0

    def test_zero_accuracy(self):
        preds = ["a", "a", "a"]
        refs = ["b", "b", "b"]
        result = compute_classification_metrics(preds, refs, labels=["a", "b"])
        assert result["accuracy"] == 0.0

    def test_macro_f1(self):
        # 2 classes, balanced, all correct
        preds = ["pos", "neg", "pos", "neg"]
        refs = ["pos", "neg", "pos", "neg"]
        result = compute_classification_metrics(preds, refs, labels=["pos", "neg"])
        assert abs(result["f1"] - 1.0) < 1e-6

    def test_length_mismatch_raises(self):
        with pytest.raises(ValueError):
            compute_classification_metrics(["a"], ["a", "b"])
