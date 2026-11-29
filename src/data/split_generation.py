"""Generate reproducible train/validation assignments.

Ictal clips are assigned by complete metadata-inferred candidate event.
Interictal clips are randomly assigned per subject.

Official test clips are deliberately excluded.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.data.event_grouping import build_ictal_event_groups


REQUIRED_COLUMNS = {"subject", "category", "segment_id", "relative_path"}


def generate_train_validation_split(
    manifest: pd.DataFrame,
    seed: int = 42,
    validation_interictal_fraction: float = 0.20,
) -> pd.DataFrame:
    """Create deterministic train/validation assignments.

    For each subject:
      - Hold out one complete candidate ictal event for validation.
      - Assign remaining candidate ictal events to training.
      - Randomly assign the requested fraction of interictal clips to
        validation; remaining interictal clips go to training.
      - Exclude official test clips.

    Random streams are independently derived per subject and purpose.
    This makes results stable if subject iteration order changes.

    Returns:
        A DataFrame containing train/validation records only, with
        additional `split` and `event_id` columns.

    Note:
        Interictal recording-level independence cannot be guaranteed
        because original recording provenance is unavailable.
    """
    missing = REQUIRED_COLUMNS - set(manifest.columns)
    if missing:
        raise ValueError(
            f"Manifest is missing required columns: {sorted(missing)}"
        )

    if not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError("seed must be a non-negative integer.")

    if not 0 < validation_interictal_fraction < 1:
        raise ValueError(
            "validation_interictal_fraction must be between 0 and 1."
        )

    data = manifest.copy()
    data["category"] = data["category"].astype(str).str.lower()

    if data[["subject", "category", "relative_path"]].isna().any().any():
        raise ValueError("Subject, category, and relative_path cannot be missing.")

    if data["relative_path"].duplicated().any():
        raise ValueError("Manifest contains duplicate relative paths.")

    allowed_categories = {"ictal", "interictal", "test"}
    unexpected = set(data["category"].unique()) - allowed_categories
    if unexpected:
        raise ValueError(f"Unexpected categories: {sorted(unexpected)}")

    subjects = sorted(data["subject"].astype(str).unique())
    if not subjects:
        raise ValueError("Manifest contains no subjects.")

    # Reconstruct and validate candidate ictal event groups.
    event_manifest = build_ictal_event_groups(data)

    subject_seed_index = {
        subject: index for index, subject in enumerate(subjects)
    }

    assignments = []

    for subject in subjects:
        subject_data = data.loc[data["subject"].astype(str) == subject]

        ictal = event_manifest.loc[
            event_manifest["subject"].astype(str) == subject
        ].copy()

        interictal = subject_data.loc[
            subject_data["category"] == "interictal"
        ].copy()

        if ictal.empty:
            raise ValueError(f"{subject}: no ictal clips found.")

        if interictal.empty:
            raise ValueError(f"{subject}: no interictal clips found.")

        events = sorted(ictal["event_id"].unique().tolist())

        if len(events) < 2:
            raise ValueError(
                f"{subject}: at least two candidate ictal events are "
                "required to hold one out for validation."
            )

        index = subject_seed_index[subject]

        event_rng = np.random.default_rng(
            np.random.SeedSequence([int(seed), index, 0])
        )
        interictal_rng = np.random.default_rng(
            np.random.SeedSequence([int(seed), index, 1])
        )

        validation_event = events[
            int(event_rng.integers(0, len(events)))
        ]

        ictal["split"] = np.where(
            ictal["event_id"] == validation_event,
            "validation",
            "train",
        )

        interictal = interictal.copy()
        n_validation = int(
            round(len(interictal) * validation_interictal_fraction)
        )
        n_validation = max(1, min(n_validation, len(interictal) - 1))

        permutation = interictal_rng.permutation(len(interictal))
        validation_indices = permutation[:n_validation]

        interictal["split"] = "train"
        interictal.iloc[
            validation_indices,
            interictal.columns.get_loc("split"),
        ] = "validation"
        interictal["event_id"] = pd.NA

        assignments.extend([ictal, interictal])

    result = pd.concat(assignments, ignore_index=True)

    # Final integrity checks.
    if result["category"].eq("test").any():
        raise AssertionError("Official test records entered the split.")

    if result["relative_path"].duplicated().any():
        raise AssertionError("A file was assigned more than once.")

    if set(result["split"].unique()) != {"train", "validation"}:
        raise AssertionError("Expected both train and validation assignments.")

    expected_paths = set(
        data.loc[data["category"].isin(["ictal", "interictal"]), "relative_path"]
    )
    actual_paths = set(result["relative_path"])

    if actual_paths != expected_paths:
        raise AssertionError(
            "Train/validation assignments do not cover all labeled "
            "training clips exactly once."
        )

    # Each candidate ictal event must belong to exactly one split.
    ictal_result = result.loc[result["category"] == "ictal"]
    event_split_counts = ictal_result.groupby("event_id")["split"].nunique()

    if not event_split_counts.eq(1).all():
        raise AssertionError("An ictal event was divided across splits.")

    # Each subject must have exactly one held-out candidate ictal event.
    for subject in subjects:
        subject_ictal = ictal_result.loc[
            ictal_result["subject"].astype(str) == subject
        ]
        held_out_events = subject_ictal.loc[
            subject_ictal["split"] == "validation", "event_id"
        ].nunique()

        if held_out_events != 1:
            raise AssertionError(
                f"{subject}: expected exactly one validation event, "
                f"found {held_out_events}."
            )

    return result.sort_values(
        ["subject", "split", "category", "segment_id"],
        kind="stable",
    ).reset_index(drop=True)


def summarize_splits(split_manifest: pd.DataFrame) -> pd.DataFrame:
    """Return per-subject, per-split class counts."""
    required = {"subject", "split", "category", "relative_path"}
    missing = required - set(split_manifest.columns)

    if missing:
        raise ValueError(
            f"Split manifest is missing columns: {sorted(missing)}"
        )

    summary = (
        split_manifest.groupby(
            ["subject", "split", "category"], sort=True
        )
        .size()
        .unstack("category", fill_value=0)
        .reset_index()
    )

    for category in ("ictal", "interictal"):
        if category not in summary.columns:
            summary[category] = 0

    return summary[
        ["subject", "split", "ictal", "interictal"]
    ]
