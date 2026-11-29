"""Reconstruct candidate ictal events from segment IDs and latency metadata.

Important:
    These are metadata-inferred candidate events, not clinically verified
    seizure boundaries.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


REQUIRED_COLUMNS = {
    "subject",
    "category",
    "segment_id",
    "latency_seconds",
}


def build_ictal_event_groups(manifest: pd.DataFrame) -> pd.DataFrame:
    """Return one row per ictal clip with its inferred candidate event ID.

    A new candidate event begins whenever latency decreases after sorting
    ictal clips by numeric segment ID.

    Raises:
        ValueError: If required metadata is missing or inconsistent.
    """
    missing = REQUIRED_COLUMNS - set(manifest.columns)
    if missing:
        raise ValueError(
            f"Manifest is missing required columns: {sorted(missing)}"
        )

    ictal = manifest.loc[
        manifest["category"].astype(str).str.lower() == "ictal"
    ].copy()

    if ictal.empty:
        raise ValueError("Manifest contains no ictal records.")

    if ictal["subject"].isna().any():
        raise ValueError("Ictal records contain missing subject labels.")

    ictal["segment_id"] = pd.to_numeric(
        ictal["segment_id"], errors="coerce"
    )
    ictal["latency_seconds"] = pd.to_numeric(
        ictal["latency_seconds"], errors="coerce"
    )

    if ictal[["segment_id", "latency_seconds"]].isna().any().any():
        raise ValueError("Ictal segment IDs and latencies must be numeric.")

    if not np.isfinite(
        ictal[["segment_id", "latency_seconds"]].to_numpy(dtype=float)
    ).all():
        raise ValueError("Ictal segment IDs and latencies must be finite.")

    if (ictal["segment_id"] % 1 != 0).any():
        raise ValueError("Ictal segment IDs must be integers.")

    ictal["segment_id"] = ictal["segment_id"].astype("int64")

    grouped_records = []

    for subject, subject_df in ictal.groupby("subject", sort=True):
        subject_df = subject_df.sort_values(
            "segment_id", kind="stable"
        ).copy()

        if subject_df["segment_id"].duplicated().any():
            duplicates = subject_df.loc[
                subject_df["segment_id"].duplicated(keep=False),
                "segment_id",
            ].tolist()
            raise ValueError(
                f"{subject}: duplicate ictal segment IDs: {duplicates[:10]}"
            )

        segment_ids = subject_df["segment_id"].to_numpy()

        if len(segment_ids) > 1 and not np.all(np.diff(segment_ids) == 1):
            raise ValueError(
                f"{subject}: ictal segment IDs are not consecutive. "
                "Check for missing or misclassified files before grouping."
            )

        latencies = subject_df["latency_seconds"].to_numpy(dtype=float)

        # A negative latency difference marks a candidate event boundary.
        event_starts = np.r_[
            0,
            np.flatnonzero(np.diff(latencies) < 0) + 1,
        ]

        # In the audited dataset, every candidate event starts at 0 seconds.
        # A decrease to a nonzero latency is treated as inconsistent metadata,
        # not as a valid event reset.
        for start in event_starts[1:]:
            if not np.isclose(latencies[start], 0.0, atol=1e-9, rtol=0.0):
                raise ValueError(
                    f"{subject}: latency is not strictly increasing within "
                    "an event and the decrease does not reset to zero."
                )

        event_numbers = np.zeros(len(subject_df), dtype=int)

        for event_index, start in enumerate(event_starts):
            end = (
                event_starts[event_index + 1]
                if event_index + 1 < len(event_starts)
                else len(subject_df)
            )

            event_latencies = latencies[start:end]

            if len(event_latencies) > 1 and not np.all(
                np.diff(event_latencies) > 0
            ):
                raise ValueError(
                    f"{subject}: latency is not strictly increasing "
                    f"within candidate event {event_index + 1}."
                )

            event_numbers[start:end] = event_index + 1

        subject_df["event_number"] = event_numbers
        subject_df["event_id"] = [
            f"{subject}_event_{number:03d}"
            for number in event_numbers
        ]

        grouped_records.append(subject_df)

    result = pd.concat(grouped_records, ignore_index=True)

    return result.sort_values(
        ["subject", "segment_id"], kind="stable"
    ).reset_index(drop=True)


def summarize_ictal_events(event_manifest: pd.DataFrame) -> pd.DataFrame:
    """Summarize candidate event ranges and clip counts."""
    required = {"subject", "event_id", "segment_id", "latency_seconds"}
    missing = required - set(event_manifest.columns)

    if missing:
        raise ValueError(
            f"Event manifest is missing columns: {sorted(missing)}"
        )

    summary = (
        event_manifest.groupby(
            ["subject", "event_id"], sort=True
        )
        .agg(
            first_segment=("segment_id", "min"),
            last_segment=("segment_id", "max"),
            clip_count=("segment_id", "size"),
            first_latency_seconds=("latency_seconds", "first"),
            last_latency_seconds=("latency_seconds", "last"),
        )
        .reset_index()
    )

    return summary
