import pandas as pd
import pytest

from src.data.split_generation import (
    generate_train_validation_split,
    summarize_splits,
)


def make_manifest():
    rows = []

    for subject in ["Dog_3", "Patient_4"]:
        # Two candidate events, three clips each.
        segment_id = 1

        for event in range(2):
            for latency in range(3):
                rows.append({
                    "subject": subject,
                    "category": "ictal",
                    "segment_id": segment_id,
                    "relative_path": (
                        f"data/raw/{subject}/{subject}_ictal_{segment_id}.mat"
                    ),
                    "latency_seconds": float(latency),
                })
                segment_id += 1

        # Ten interictal clips.
        for index in range(10):
            rows.append({
                "subject": subject,
                "category": "interictal",
                "segment_id": index + 1,
                "relative_path": (
                    f"data/raw/{subject}/{subject}_interictal_{index + 1}.mat"
                ),
                "latency_seconds": float("nan"),
            })

        # Three official test clips.
        for index in range(3):
            rows.append({
                "subject": subject,
                "category": "test",
                "segment_id": index + 1,
                "relative_path": (
                    f"data/raw/{subject}/{subject}_test_{index + 1}.mat"
                ),
                "latency_seconds": float("nan"),
            })

    return pd.DataFrame(rows)


def test_split_excludes_official_test_and_covers_training_data():
    manifest = make_manifest()
    result = generate_train_validation_split(manifest, seed=42)

    assert not result["category"].eq("test").any()
    assert len(result) == 2 * (6 + 10)
    assert set(result["relative_path"]) == set(
        manifest.loc[
            manifest["category"].isin(["ictal", "interictal"]),
            "relative_path",
        ]
    )


def test_each_ictal_event_is_kept_in_one_split():
    result = generate_train_validation_split(make_manifest(), seed=42)
    ictal = result.loc[result["category"] == "ictal"]

    assert ictal.groupby("event_id")["split"].nunique().eq(1).all()

    for subject in ["Dog_3", "Patient_4"]:
        validation = ictal.loc[
            (ictal["subject"] == subject)
            & (ictal["split"] == "validation")
        ]
        assert len(validation) == 3


def test_interictal_validation_fraction_is_20_percent():
    result = generate_train_validation_split(make_manifest(), seed=42)
    interictal = result.loc[result["category"] == "interictal"]

    for subject in ["Dog_3", "Patient_4"]:
        subject_data = interictal.loc[
            interictal["subject"] == subject
        ]
        assert (subject_data["split"] == "validation").sum() == 2


def test_same_seed_produces_identical_assignments():
    manifest = make_manifest()

    first = generate_train_validation_split(manifest, seed=42)
    second = generate_train_validation_split(manifest, seed=42)

    columns = ["relative_path", "split", "event_id"]
    pd.testing.assert_frame_equal(
        first[columns].reset_index(drop=True),
        second[columns].reset_index(drop=True),
    )


def test_different_seed_can_change_assignments():
    manifest = make_manifest()

    first = generate_train_validation_split(manifest, seed=42)
    second = generate_train_validation_split(manifest, seed=99)

    first_assignments = first.set_index("relative_path")["split"]
    second_assignments = second.set_index("relative_path")["split"]

    assert not first_assignments.equals(second_assignments)


def test_summary_reports_class_counts():
    result = generate_train_validation_split(make_manifest(), seed=42)
    summary = summarize_splits(result)

    assert set(summary.columns) == {
        "subject", "split", "ictal", "interictal"
    }
    assert len(summary) == 4


def test_rejects_duplicate_paths():
    manifest = make_manifest()
    manifest.loc[1, "relative_path"] = manifest.loc[0, "relative_path"]

    with pytest.raises(ValueError, match="duplicate"):
        generate_train_validation_split(manifest)


def test_rejects_invalid_validation_fraction():
    with pytest.raises(ValueError, match="between 0 and 1"):
        generate_train_validation_split(
            make_manifest(),
            validation_interictal_fraction=1.0,
        )


def test_rejects_subject_with_only_one_ictal_event():
    manifest = make_manifest()
    mask = (
        (manifest["subject"] == "Dog_3")
        & (manifest["category"] == "ictal")
    )
    manifest = manifest.loc[~mask | (manifest["segment_id"] <= 3)].copy()

    with pytest.raises(ValueError, match="at least two"):
        generate_train_validation_split(manifest)
