
import numpy as np
import pandas as pd
import pytest
import torch

from src.data.dataset import (
    EEGClipDataset,
    fit_subject_standardizer,
)
from src.data.preprocessing import ChannelStandardizer


def test_fit_uses_only_subject_training_clips(synthetic_project):
    root, manifest = synthetic_project

    normalizer = fit_subject_standardizer(
        manifest, root, "Dog_3"
    )

    assert normalizer.statistics().n_clips == 2
    assert normalizer._fit_subject == "Dog_3"


def test_dataset_returns_expected_training_sample(synthetic_project):
    root, manifest = synthetic_project
    normalizer = fit_subject_standardizer(
        manifest, root, "Dog_3"
    )

    dataset = EEGClipDataset(
        manifest, root, "Dog_3", "train", normalizer
    )

    sample = dataset[0]

    assert len(dataset) == 2
    assert sample["signal"].shape == (2, 100)
    assert sample["signal"].dtype == torch.float32
    assert torch.isfinite(sample["signal"]).all()
    assert sample["label"].item() == 1.0
    assert sample["metadata"]["subject"] == "Dog_3"
    assert sample["metadata"]["split"] == "train"


def test_validation_does_not_modify_normalizer(synthetic_project):
    root, manifest = synthetic_project
    normalizer = fit_subject_standardizer(
        manifest, root, "Dog_3"
    )

    before = normalizer.statistics()
    before_mean = before.mean.copy()
    before_scale = before.scale.copy()
    before_n_clips = before.n_clips
    before_n_samples = before.n_samples

    dataset = EEGClipDataset(
        manifest, root, "Dog_3", "validation", normalizer
    )
    sample = dataset[0]

    after = normalizer.statistics()

    assert len(dataset) == 2
    assert sample["metadata"]["split"] == "validation"
    np.testing.assert_array_equal(after.mean, before_mean)
    np.testing.assert_array_equal(after.scale, before_scale)
    assert after.n_clips == before_n_clips
    assert after.n_samples == before_n_samples


def test_rejects_normalizer_from_another_subject(synthetic_project):
    root, manifest = synthetic_project
    normalizer = fit_subject_standardizer(
        manifest, root, "Dog_3"
    )

    with pytest.raises(ValueError, match="not fitted for this subject"):
        EEGClipDataset(
            manifest, root, "Patient_7", "train", normalizer
        )


def test_rejects_changed_training_manifest(synthetic_project):
    root, manifest = synthetic_project
    normalizer = fit_subject_standardizer(
        manifest, root, "Dog_3"
    )

    changed = manifest.copy()
    mask = (
        (changed["subject"] == "Dog_3")
        & (changed["split"] == "train")
        & (changed["category"] == "interictal")
    )
    changed.loc[mask, "relative_path"] = (
        "data/raw/Dog_3/replaced_training_file.mat"
    )

    with pytest.raises(ValueError, match="training records do not match"):
        EEGClipDataset(
            changed, root, "Dog_3", "train", normalizer
        )


def test_rejects_unfitted_normalizer(synthetic_project):
    root, manifest = synthetic_project

    with pytest.raises(ValueError, match="has not been fitted"):
        EEGClipDataset(
            manifest,
            root,
            "Dog_3",
            "train",
            ChannelStandardizer(),
        )


def test_rejects_test_split(synthetic_project):
    root, manifest = synthetic_project
    normalizer = fit_subject_standardizer(
        manifest, root, "Dog_3"
    )

    with pytest.raises(ValueError, match="only train and validation"):
        EEGClipDataset(
            manifest, root, "Dog_3", "test", normalizer
        )


def test_rejects_invalid_indices(synthetic_project):
    root, manifest = synthetic_project
    normalizer = fit_subject_standardizer(
        manifest, root, "Dog_3"
    )
    dataset = EEGClipDataset(
        manifest, root, "Dog_3", "train", normalizer
    )

    with pytest.raises(IndexError):
        dataset[-1]

    with pytest.raises(IndexError):
        dataset[len(dataset)]

    with pytest.raises(TypeError):
        dataset[1.5]


def test_rejects_manifest_without_training_records(synthetic_project):
    root, manifest = synthetic_project
    only_validation = manifest[
        (manifest["subject"] == "Dog_3")
        & (manifest["split"] == "validation")
    ]

    with pytest.raises(ValueError, match="No training clips found"):
        fit_subject_standardizer(
            only_validation, root, "Dog_3"
        )

def test_rejects_manifest_without_segment_id(synthetic_project):
    root, manifest = synthetic_project
    manifest = manifest.drop(columns=["segment_id"])

    with pytest.raises(ValueError, match="segment_id"):
        fit_subject_standardizer(manifest, root, "Dog_3")


@pytest.mark.parametrize(
    ("bad_value", "message"),
    [
        ("not-a-number", "invalid segment IDs"),
        (1.5, "segment IDs must be integers"),
        (np.inf, "invalid segment IDs"),
    ],
)
def test_rejects_invalid_segment_ids(
    synthetic_project, bad_value, message
):
    root, manifest = synthetic_project
    manifest = manifest.copy()
    manifest["segment_id"] = manifest["segment_id"].astype(object)
    manifest.loc[0, "segment_id"] = bad_value

    with pytest.raises(ValueError, match=message):
        fit_subject_standardizer(manifest, root, "Dog_3")

