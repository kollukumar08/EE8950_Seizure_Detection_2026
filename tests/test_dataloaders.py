import pytest
import torch
from torch.utils.data import RandomSampler, SequentialSampler

from src.data.dataloaders import build_subject_dataloaders


def test_builds_correct_train_and_validation_batches(synthetic_project):
    root, manifest = synthetic_project

    train_loader, validation_loader, standardizer = (
        build_subject_dataloaders(
            manifest=manifest,
            project_root=root,
            subject="Dog_3",
            batch_size=2,
            seed=42,
            num_workers=0,
            pin_memory=False,
        )
    )

    train_batch = next(iter(train_loader))
    validation_batch = next(iter(validation_loader))

    assert train_batch["signal"].shape == (2, 2, 100)
    assert validation_batch["signal"].shape == (2, 2, 100)

    assert train_batch["label"].shape == (2,)
    assert validation_batch["label"].shape == (2,)

    assert train_batch["signal"].dtype == torch.float32
    assert train_batch["label"].dtype == torch.float32

    assert torch.isfinite(train_batch["signal"]).all()
    assert torch.isfinite(validation_batch["signal"]).all()

    assert train_batch["metadata"]["subject"] == ["Dog_3", "Dog_3"]
    assert train_batch["metadata"]["split"] == ["train", "train"]
    assert validation_batch["metadata"]["split"] == [
        "validation",
        "validation",
    ]

    assert train_batch["metadata"]["event_id"] == [None, None]
    assert standardizer.fitted
    assert standardizer._fit_subject == "Dog_3"
    assert standardizer.statistics().n_clips == 2


def test_training_shuffles_and_validation_preserves_order(synthetic_project):
    root, manifest = synthetic_project

    train_loader, validation_loader, _ = build_subject_dataloaders(
        manifest=manifest,
        project_root=root,
        subject="Dog_3",
        batch_size=1,
        seed=42,
        num_workers=0,
        pin_memory=False,
    )

    assert isinstance(train_loader.sampler, RandomSampler)
    assert isinstance(validation_loader.sampler, SequentialSampler)

    validation_paths = [
        batch["metadata"]["relative_path"][0]
        for batch in validation_loader
    ]

    expected_paths = (
        manifest[
            (manifest["subject"] == "Dog_3")
            & (manifest["split"] == "validation")
        ]["relative_path"]
        .tolist()
    )

    assert validation_paths == expected_paths


def test_different_subject_gets_its_own_normalizer(synthetic_project):
    root, manifest = synthetic_project

    _, _, standardizer = build_subject_dataloaders(
        manifest=manifest,
        project_root=root,
        subject="Patient_7",
        batch_size=2,
        num_workers=0,
        pin_memory=False,
    )

    assert standardizer._fit_subject == "Patient_7"
    assert standardizer.statistics().n_clips == 2


@pytest.mark.parametrize("batch_size", [0, -1, 1.5, True])
def test_rejects_invalid_batch_size(synthetic_project, batch_size):
    root, manifest = synthetic_project

    with pytest.raises((TypeError, ValueError)):
        build_subject_dataloaders(
            manifest, root, "Dog_3", batch_size=batch_size
        )


@pytest.mark.parametrize("num_workers", [-1, 1.5, True])
def test_rejects_invalid_worker_count(synthetic_project, num_workers):
    root, manifest = synthetic_project

    with pytest.raises((TypeError, ValueError)):
        build_subject_dataloaders(
            manifest, root, "Dog_3", num_workers=num_workers
        )


@pytest.mark.parametrize("seed", [-1, 2**63 - 1, 1.5, True])
def test_rejects_invalid_seed(synthetic_project, seed):
    root, manifest = synthetic_project

    with pytest.raises((TypeError, ValueError)):
        build_subject_dataloaders(
            manifest, root, "Dog_3", seed=seed
        )
