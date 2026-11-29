import pandas as pd
import pytest

from src.data.event_grouping import (
    build_ictal_event_groups,
    summarize_ictal_events,
)


def make_manifest():
    return pd.DataFrame({
        "subject": ["Dog_3"] * 6,
        "category": ["ictal"] * 6,
        "segment_id": [1, 2, 3, 4, 5, 6],
        "latency_seconds": [0, 1, 2, 0, 1, 2],
    })


def test_groups_latency_resets_into_candidate_events():
    result = build_ictal_event_groups(make_manifest())

    assert result["event_id"].nunique() == 2
    assert result["event_id"].iloc[:3].nunique() == 1
    assert result["event_id"].iloc[3:].nunique() == 1
    assert result["event_id"].iloc[0] != result["event_id"].iloc[3]


def test_event_summary_has_correct_ranges_and_counts():
    result = build_ictal_event_groups(make_manifest())
    summary = summarize_ictal_events(result)

    assert summary["first_segment"].tolist() == [1, 4]
    assert summary["last_segment"].tolist() == [3, 6]
    assert summary["clip_count"].tolist() == [3, 3]


def test_rejects_duplicate_segment_ids():
    manifest = make_manifest()
    manifest.loc[5, "segment_id"] = 5

    with pytest.raises(ValueError, match="duplicate"):
        build_ictal_event_groups(manifest)


def test_rejects_missing_segment_ids():
    manifest = make_manifest()
    manifest.loc[2, "segment_id"] = 8

    with pytest.raises(ValueError, match="not consecutive"):
        build_ictal_event_groups(manifest)


def test_rejects_missing_latency():
    manifest = make_manifest()
    manifest.loc[2, "latency_seconds"] = float("nan")

    with pytest.raises(ValueError, match="must be numeric"):
        build_ictal_event_groups(manifest)


def test_rejects_non_increasing_latency_inside_event():
    manifest = make_manifest()
    manifest["latency_seconds"] = [0, 2, 1, 0, 1, 2]

    with pytest.raises(ValueError, match="strictly increasing"):
        build_ictal_event_groups(manifest)


def test_rejects_missing_required_columns():
    manifest = make_manifest().drop(columns=["latency_seconds"])

    with pytest.raises(ValueError, match="missing required columns"):
        build_ictal_event_groups(manifest)


def test_rejects_manifest_without_ictal_records():
    manifest = make_manifest()
    manifest["category"] = "interictal"

    with pytest.raises(ValueError, match="no ictal records"):
        build_ictal_event_groups(manifest)
