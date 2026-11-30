"""Tests for EEG experiment checkpointing."""

import numpy as np
import pytest
import torch
from torch import nn

from src.data.preprocessing import ChannelStandardizer
from src.training.checkpoint import (
    build_checkpoint,
    load_checkpoint,
    save_checkpoint,
)


def make_standardizer():
    rng = np.random.default_rng(42)
    standardizer = ChannelStandardizer()
    standardizer.fit([
        rng.normal(size=(2, 100)),
        rng.normal(size=(2, 120)),
    ])
    standardizer._fit_subject = "Dog_3"
    standardizer._fit_training_fingerprint = "test-fingerprint"
    return standardizer


def make_checkpoint():
    model = nn.Linear(2, 1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)

    return build_checkpoint(
        model=model,
        optimizer=optimizer,
        epoch=3,
        best_val_auroc=0.85,
        threshold=0.4,
        subject="Dog_3",
        architecture="cnn",
        seed=42,
        model_config={"in_channels": 2},
        training_config={"epochs": 50},
        pos_weight=8.5,
        standardizer=make_standardizer(),
    )


def test_checkpoint_contains_required_provenance():
    checkpoint = make_checkpoint()

    assert checkpoint["subject"] == "Dog_3"
    assert checkpoint["architecture"] == "cnn"
    assert checkpoint["epoch"] == 3
    assert checkpoint["seed"] == 42
    assert checkpoint["normalizer"]["fit_subject"] == "Dog_3"
    assert checkpoint["normalizer"]["training_fingerprint"] == (
        "test-fingerprint"
    )
    assert isinstance(checkpoint["normalizer"]["mean"], torch.Tensor)
    assert isinstance(checkpoint["normalizer"]["scale"], torch.Tensor)


def test_checkpoint_save_and_load_round_trip(tmp_path):
    checkpoint = make_checkpoint()
    path = tmp_path / "nested" / "best.pt"

    saved_path = save_checkpoint(checkpoint, path)
    loaded = load_checkpoint(saved_path)

    assert saved_path.is_file()
    assert loaded["subject"] == checkpoint["subject"]
    assert loaded["epoch"] == checkpoint["epoch"]
    assert loaded["best_val_auroc"] == pytest.approx(0.85)
    assert loaded["threshold"] == pytest.approx(0.4)

    torch.testing.assert_close(
        loaded["normalizer"]["mean"],
        checkpoint["normalizer"]["mean"],
    )
    torch.testing.assert_close(
        loaded["normalizer"]["scale"],
        checkpoint["normalizer"]["scale"],
    )


def test_checkpoint_rejects_wrong_standardizer_subject():
    standardizer = make_standardizer()
    standardizer._fit_subject = "Patient_4"

    model = nn.Linear(2, 1)
    optimizer = torch.optim.AdamW(model.parameters())

    with pytest.raises(ValueError, match="subject"):
        build_checkpoint(
            model=model,
            optimizer=optimizer,
            epoch=1,
            best_val_auroc=0.7,
            threshold=0.5,
            subject="Dog_3",
            architecture="cnn",
            seed=42,
            model_config={},
            training_config={},
            pos_weight=1.0,
            standardizer=standardizer,
        )


def test_checkpoint_rejects_invalid_threshold():
    standardizer = make_standardizer()
    model = nn.Linear(2, 1)
    optimizer = torch.optim.AdamW(model.parameters())

    with pytest.raises(ValueError, match="threshold"):
        build_checkpoint(
            model=model,
            optimizer=optimizer,
            epoch=1,
            best_val_auroc=0.7,
            threshold=1.5,
            subject="Dog_3",
            architecture="cnn",
            seed=42,
            model_config={},
            training_config={},
            pos_weight=1.0,
            standardizer=standardizer,
        )


def test_load_checkpoint_rejects_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_checkpoint(tmp_path / "missing.pt")
