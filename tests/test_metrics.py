"""Tests for binary EEG seizure classification metrics."""

import numpy as np
import pytest

from src.training.metrics import calculate_binary_metrics


def test_perfect_classification():
    result = calculate_binary_metrics(
        y_true=[0, 0, 1, 1],
        y_prob=[0.1, 0.2, 0.8, 0.9],
    )

    assert result["auroc"] == 1.0
    assert result["auprc"] == 1.0
    assert result["accuracy"] == 1.0
    assert result["precision"] == 1.0
    assert result["recall"] == 1.0
    assert result["specificity"] == 1.0
    assert result["f1"] == 1.0
    assert result["tn"] == 2
    assert result["fp"] == 0
    assert result["fn"] == 0
    assert result["tp"] == 2


def test_imbalanced_classification():
    result = calculate_binary_metrics(
        y_true=[0] * 90 + [1] * 10,
        y_prob=[0.1] * 90 + [0.9] * 10,
    )

    assert result["auroc"] == 1.0
    assert result["auprc"] == 1.0
    assert result["tp"] == 10
    assert result["tn"] == 90


def test_custom_threshold_changes_predictions():
    result = calculate_binary_metrics(
        y_true=[0, 0, 1, 1],
        y_prob=[0.3, 0.4, 0.5, 0.6],
        threshold=0.55,
    )

    assert result["tp"] == 1
    assert result["fn"] == 1
    assert result["tn"] == 2
    assert result["fp"] == 0
    assert result["threshold"] == 0.55


def test_single_class_without_positives():
    result = calculate_binary_metrics(
        y_true=[0, 0, 0],
        y_prob=[0.1, 0.2, 0.3],
    )

    assert np.isnan(result["auroc"])
    assert np.isnan(result["auprc"])
    assert result["specificity"] == 1.0
    assert result["recall"] == 0.0


def test_single_class_with_only_positives():
    result = calculate_binary_metrics(
        y_true=[1, 1, 1],
        y_prob=[0.8, 0.9, 0.7],
    )

    assert np.isnan(result["auroc"])
    assert result["auprc"] == 1.0
    assert result["recall"] == 1.0
    assert result["specificity"] == 0.0


@pytest.mark.parametrize(
    "y_true,y_prob",
    [
        ([], []),
        ([0, 1], [0.2]),
        ([[0, 1]], [0.2, 0.8]),
        ([0, 2], [0.2, 0.8]),
        ([0, 1], [0.2, np.nan]),
        ([0, 1], [0.2, np.inf]),
        ([0, 1], [-0.1, 0.8]),
        ([0, 1], [0.2, 1.1]),
    ],
)
def test_invalid_inputs_raise_error(y_true, y_prob):
    with pytest.raises(ValueError):
        calculate_binary_metrics(y_true, y_prob)


@pytest.mark.parametrize("threshold", [-0.1, 1.1, np.nan, np.inf, True, "0.5"])
def test_invalid_threshold_raises_error(threshold):
    with pytest.raises(ValueError):
        calculate_binary_metrics([0, 1], [0.2, 0.8], threshold)


def test_threshold_zero_and_one_are_allowed():
    low = calculate_binary_metrics([0, 1], [0.2, 0.8], threshold=0.0)
    high = calculate_binary_metrics([0, 1], [0.2, 0.8], threshold=1.0)

    assert low["tp"] == 1
    assert high["tp"] == 0
