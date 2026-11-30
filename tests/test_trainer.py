"""Unit tests for the EEG training and validation engine."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from src.training.trainer import (
    _run_training_epoch,
    _run_validation_epoch,
    _validate_batch,
    _validate_loader_pair,
    _validate_training_configuration,
    calculate_training_pos_weight,
    select_validation_threshold,
)


class TinyEEGDataset(Dataset):
    def __init__(self):
        self.signals = torch.tensor([
            [[0.0, 1.0, 0.5], [1.0, 0.0, 0.5]],
            [[1.0, 0.0, 0.5], [0.0, 1.0, 0.5]],
            [[0.2, 0.8, 0.4], [0.8, 0.2, 0.4]],
            [[0.8, 0.2, 0.4], [0.2, 0.8, 0.4]],
        ], dtype=torch.float32)
        self.labels = torch.tensor([0.0, 1.0, 0.0, 1.0])

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        return {
            "signal": self.signals[index],
            "label": self.labels[index],
        }


class TinyBinaryModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(6, 1)

    def forward(self, signals):
        return self.linear(signals.flatten(start_dim=1)).squeeze(1)


def test_training_pos_weight_uses_training_records():
    loader = SimpleNamespace(
        dataset=SimpleNamespace(
            records=pd.DataFrame({
                "category": ["ictal"] * 2 + ["interictal"] * 6
            })
        )
    )
    assert calculate_training_pos_weight(loader) == pytest.approx(3.0)


def test_training_pos_weight_requires_both_classes():
    loader = SimpleNamespace(
        dataset=SimpleNamespace(
            records=pd.DataFrame({
                "category": ["interictal", "interictal"]
            })
        )
    )
    with pytest.raises(ValueError, match="both ictal and interictal"):
        calculate_training_pos_weight(loader)


def test_training_pos_weight_requires_category_column():
    loader = SimpleNamespace(
        dataset=SimpleNamespace(records=pd.DataFrame({"label": [0, 1]}))
    )
    with pytest.raises(ValueError, match="category"):
        calculate_training_pos_weight(loader)


def test_threshold_selection_perfect_separation():
    labels = np.array([0, 0, 1, 1])
    probabilities = np.array([0.1, 0.2, 0.8, 0.9])
    assert select_validation_threshold(labels, probabilities) == pytest.approx(0.8)


def test_threshold_selection_tie_prefers_half():
    labels = np.array([0, 1, 0, 1])
    probabilities = np.array([0.5, 0.5, 0.5, 0.5])
    assert select_validation_threshold(labels, probabilities) == pytest.approx(0.5)


@pytest.mark.parametrize(
    "labels, probabilities, error, message",
    [
        (np.array([[0, 1]]), np.array([0.2, 0.8]), ValueError, "one-dimensional"),
        (np.array([0, 1]), np.array([0.2]), ValueError, "equal in length"),
        (np.array([], dtype=int), np.array([]), ValueError, "non-empty"),
        (np.array([0, 2]), np.array([0.2, 0.8]), ValueError, "binary"),
        (np.array([0, 1]), np.array([np.nan, 0.8]), ValueError, "finite"),
        (np.array([0, 1]), np.array([-0.1, 0.8]), ValueError, "between 0 and 1"),
        (np.array([0, 1]), np.array(["low", "high"]), TypeError, "numeric"),
    ],
)
def test_threshold_selection_rejects_invalid_inputs(
    labels, probabilities, error, message
):
    with pytest.raises(error, match=message):
        select_validation_threshold(labels, probabilities)


def test_validate_batch_accepts_valid_data():
    signals = torch.randn(4, 2, 10)
    labels = torch.tensor([0.0, 1.0, 0.0, 1.0])
    logits = torch.randn(4)
    assert _validate_batch(signals, labels, logits) is None


@pytest.mark.parametrize(
    "signals, labels, logits, error, message",
    [
        (torch.randn(2, 10), torch.tensor([0.0, 1.0]), None,
         ValueError, r"shape \[B, C, T\]"),
        (torch.randn(2, 1, 10), torch.tensor([[0.0, 1.0]]), None,
         ValueError, r"shape \[B\]"),
        (torch.randn(2, 1, 10), torch.tensor([0.0]), None,
         ValueError, "batch sizes"),
        (torch.empty(0, 1, 10), torch.empty(0), None,
         ValueError, "Empty batches"),
        (torch.tensor([[[float("nan")]]]), torch.tensor([0.0]), None,
         FloatingPointError, "signals"),
        (torch.randn(1, 1, 2), torch.tensor([float("inf")]), None,
         FloatingPointError, "Labels"),
        (torch.randn(1, 1, 2), torch.tensor([2.0]), None,
         ValueError, "binary"),
        (torch.randn(2, 1, 2), torch.tensor([0.0, 1.0]), torch.randn(1),
         ValueError, "Logit shape"),
        (torch.randn(2, 1, 2), torch.tensor([0.0, 1.0]),
         torch.tensor([0.0, float("nan")]),
         FloatingPointError, "logits"),
    ],
)
def test_validate_batch_rejects_invalid_data(
    signals, labels, logits, error, message
):
    with pytest.raises(error, match=message):
        _validate_batch(signals, labels, logits)


def test_training_epoch_updates_model():
    loader = DataLoader(TinyEEGDataset(), batch_size=2, shuffle=False)
    model = TinyBinaryModel()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    criterion = nn.BCEWithLogitsLoss()
    before = model.linear.weight.detach().clone()

    loss = _run_training_epoch(model, loader, optimizer, criterion, "cpu")

    assert np.isfinite(loss)
    assert not torch.equal(before, model.linear.weight.detach())
    assert model.training


def test_validation_epoch_returns_predictions_without_gradients():
    loader = DataLoader(TinyEEGDataset(), batch_size=2, shuffle=False)
    model = TinyBinaryModel()
    criterion = nn.BCEWithLogitsLoss()

    loss, labels, logits, probabilities = _run_validation_epoch(
        model, loader, criterion, "cpu"
    )

    assert np.isfinite(loss)
    assert labels.shape == logits.shape == probabilities.shape == (4,)
    assert set(np.unique(labels)) == {0, 1}
    assert np.all(np.isfinite(logits))
    assert np.all((probabilities >= 0) & (probabilities <= 1))
    assert not model.training
    assert all(p.grad is None for p in model.parameters())


def test_loader_pair_accepts_matching_provenance():
    standardizer = SimpleNamespace(
        _fit_subject="Dog_3",
        _fit_training_fingerprint="abc123",
    )
    train = SimpleNamespace(dataset=SimpleNamespace(
        subject="Dog_3", split="train", standardizer=standardizer
    ))
    validation = SimpleNamespace(dataset=SimpleNamespace(
        subject="Dog_3", split="validation", standardizer=standardizer
    ))

    assert _validate_loader_pair(train, validation, "Dog_3") is None


def test_loader_pair_rejects_different_standardizers():
    train_standardizer = SimpleNamespace(
        _fit_subject="Dog_3", _fit_training_fingerprint="abc123"
    )
    validation_standardizer = SimpleNamespace(
        _fit_subject="Dog_3", _fit_training_fingerprint="abc123"
    )
    train = SimpleNamespace(dataset=SimpleNamespace(
        subject="Dog_3", split="train", standardizer=train_standardizer
    ))
    validation = SimpleNamespace(dataset=SimpleNamespace(
        subject="Dog_3", split="validation",
        standardizer=validation_standardizer
    ))

    with pytest.raises(ValueError, match="share the same standardizer"):
        _validate_loader_pair(train, validation, "Dog_3")


def test_loader_pair_rejects_wrong_subject():
    standardizer = SimpleNamespace(
        _fit_subject="Dog_3", _fit_training_fingerprint="abc123"
    )
    train = SimpleNamespace(dataset=SimpleNamespace(
        subject="Patient_4", split="train", standardizer=standardizer
    ))
    validation = SimpleNamespace(dataset=SimpleNamespace(
        subject="Patient_4", split="validation", standardizer=standardizer
    ))

    with pytest.raises(ValueError, match="Training dataset subject"):
        _validate_loader_pair(train, validation, "Dog_3")


def test_training_configuration_accepts_valid_values():
    result = _validate_training_configuration(
        {"hidden_dim": 8},
        {
            "epochs": 5,
            "learning_rate": 0.001,
            "weight_decay": 0.0001,
            "early_stopping": {"patience": 3, "enabled": True},
        },
    )
    assert result == (5, 0.001, 0.0001, 3, True)


@pytest.mark.parametrize(
    "model_config, training_config, error, message",
    [
        ([], {"epochs": 1, "learning_rate": 0.1, "weight_decay": 0.0},
         TypeError, "model_config"),
        ({}, [], TypeError, "training_config"),
        ({}, {"learning_rate": 0.1, "weight_decay": 0.0},
         ValueError, "epochs"),
        ({}, {"epochs": True, "learning_rate": 0.1, "weight_decay": 0.0},
         TypeError, "epochs"),
        ({}, {"epochs": 0, "learning_rate": 0.1, "weight_decay": 0.0},
         ValueError, "positive"),
        ({}, {"epochs": 1, "learning_rate": 0.0, "weight_decay": 0.0},
         ValueError, "learning_rate"),
        ({}, {"epochs": 1, "learning_rate": 0.1, "weight_decay": -0.1},
         ValueError, "weight_decay"),
    ],
)
def test_training_configuration_rejects_invalid_values(
    model_config, training_config, error, message
):
    with pytest.raises(error, match=message):
        _validate_training_configuration(model_config, training_config)
