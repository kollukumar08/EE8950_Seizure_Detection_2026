"""Leakage-safe PyTorch dataset for subject-specific EEG classification."""

from pathlib import Path
import json

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from src.data.mat_loader import load_eeg_mat
from src.data.preprocessing import ChannelStandardizer
from src.data.windowing import create_windows


REQUIRED_COLUMNS = {
    "subject",
    "category",
    "relative_path",
    "sampling_rate_hz",
    "n_channels",
    "n_samples",
    "channel_names_json",
    "split",
    "segment_id",
}

LABELS = {
    "interictal": 0,
    "ictal": 1,
}


def _load_manifest(manifest):
    """Load a manifest DataFrame or CSV and validate its structure."""

    if isinstance(manifest, pd.DataFrame):
        frame = manifest.copy()
    else:
        frame = pd.read_csv(manifest)

    missing = REQUIRED_COLUMNS.difference(frame.columns)
    if missing:
        raise ValueError(
            f"Manifest is missing columns: {sorted(missing)}"
        )

    if frame.empty:
        raise ValueError("Manifest contains no records.")

    if frame["relative_path"].isna().any():
        raise ValueError("Manifest contains missing file paths.")

    if frame["relative_path"].duplicated().any():
        raise ValueError("Manifest contains duplicate file paths.")

    if frame[list(REQUIRED_COLUMNS)].isna().any().any():
        raise ValueError("Manifest contains missing required values.")

    segment_ids = pd.to_numeric(frame["segment_id"], errors="coerce")
    int64 = np.iinfo(np.int64)

    if pd.api.types.is_integer_dtype(segment_ids.dtype):
        if (
            pd.api.types.is_unsigned_integer_dtype(segment_ids.dtype)
            and (segment_ids > int64.max).any()
        ):
            raise ValueError(
                "Manifest segment IDs exceed the supported range."
            )
    else:
        segment_values = segment_ids.to_numpy(dtype=np.float64)

        if not np.isfinite(segment_values).all():
            raise ValueError("Manifest contains invalid segment IDs.")

        if not np.equal(segment_values, np.floor(segment_values)).all():
            raise ValueError("Manifest segment IDs must be integers.")

        if (
            (segment_values < -(2**63)).any()
            or (segment_values >= 2**63).any()
        ):
            raise ValueError(
                "Manifest segment IDs exceed the supported range."
            )

    frame["segment_id"] = segment_ids.astype(np.int64)

    if not set(frame["category"]).issubset(LABELS):
        raise ValueError("Manifest contains unsupported categories.")

    if not set(frame["split"]).issubset({"train", "validation", "test"}):
        raise ValueError("Manifest contains unsupported split names.")

    return frame.reset_index(drop=True)


def _load_record(row, project_root: Path):
    """Load one MAT file and verify it against its manifest metadata."""

    relative_path = Path(str(row["relative_path"]))

    if relative_path.is_absolute():
        raise ValueError("Manifest paths must be relative to project root.")

    root = project_root.resolve()
    path = (root / relative_path).resolve()

    try:
        path.relative_to(root)
    except ValueError as exc:
        raise ValueError(
            f"Manifest path escapes project root: {relative_path}"
        ) from exc

    record = load_eeg_mat(
        path,
        expected_channels=int(row["n_channels"]),
        expected_samples=int(row["n_samples"]),
        expected_sampling_rate=float(row["sampling_rate_hz"]),
    )

    try:
        expected_names = json.loads(row["channel_names_json"])
    except (TypeError, json.JSONDecodeError) as exc:
        raise ValueError(
            f"Invalid channel_names_json for {relative_path}"
        ) from exc

    if record.channel_names != expected_names:
        raise ValueError(
            f"Channel names or order differ from manifest: {relative_path}"
        )

    return record


def fit_subject_standardizer(
    manifest,
    project_root: str | Path,
    subject: str,
) -> ChannelStandardizer:
    """Fit normalization using only the selected subject's training clips."""

    frame = _load_manifest(manifest)
    root = Path(project_root)

    rows = frame[
        (frame["subject"] == subject)
        & (frame["split"] == "train")
    ]

    if rows.empty:
        raise ValueError(
            f"No training clips found for subject {subject!r}."
        )

    standardizer = ChannelStandardizer()

    for _, row in rows.iterrows():
        record = _load_record(row, root)
        standardizer.partial_fit(record.data)

    stats = standardizer.statistics()

    expected_channels = int(rows.iloc[0]["n_channels"])
    if stats.n_channels != expected_channels:
        raise ValueError("Fitted normalization channel count is incorrect.")

    # Bind these statistics to the exact subject-specific training records.
    training_paths = sorted(rows["relative_path"].astype(str).tolist())
    import hashlib

    fingerprint = hashlib.sha256(
        "\\n".join(training_paths).encode("utf-8")
    ).hexdigest()

    standardizer._fit_subject = str(subject)
    standardizer._fit_training_fingerprint = fingerprint

    return standardizer


class EEGClipDataset(Dataset):
    """Lazy-loading dataset for one subject and one data split.

    Each MAT file is one example. The default temporal windowing preserves
    the entire source clip without overlap or cross-file concatenation.

    Each item contains:
        signal: float32 tensor [channels, samples]
        label: float32 scalar tensor
        metadata: source and split information
    """

    def __init__(
        self,
        manifest,
        project_root: str | Path,
        subject: str,
        split: str,
        standardizer: ChannelStandardizer,
    ):
        if split not in {"train", "validation"}:
            raise ValueError(
                "EEGClipDataset currently supports only train and "
                "validation. Test evaluation requires verified official labels."
            )

        if not isinstance(standardizer, ChannelStandardizer):
            raise TypeError(
                "standardizer must be a fitted ChannelStandardizer."
            )

        if not standardizer.fitted:
            raise ValueError("The supplied standardizer has not been fitted.")

        self.manifest = _load_manifest(manifest)
        self.project_root = Path(project_root)
        self.subject = str(subject)
        self.split = split
        self.standardizer = standardizer

        training_rows = self.manifest[
            (self.manifest["subject"] == self.subject)
            & (self.manifest["split"] == "train")
        ]

        if training_rows.empty:
            raise ValueError(
                f"No training records found for subject {self.subject!r}."
            )

        import hashlib

        training_paths = sorted(
            training_rows["relative_path"].astype(str).tolist()
        )
        expected_fingerprint = hashlib.sha256(
            "\\n".join(training_paths).encode("utf-8")
        ).hexdigest()

        if getattr(standardizer, "_fit_subject", None) != self.subject:
            raise ValueError(
                "Normalizer was not fitted for this subject using "
                "fit_subject_standardizer()."
            )

        if getattr(
            standardizer, "_fit_training_fingerprint", None
        ) != expected_fingerprint:
            raise ValueError(
                "Normalizer training records do not match this manifest."
            )

        self.records = self.manifest[
            (self.manifest["subject"] == self.subject)
            & (self.manifest["split"] == self.split)
        ].reset_index(drop=True)

        if self.records.empty:
            raise ValueError(
                f"No {split} records found for subject {subject!r}."
            )

        channel_counts = self.records["n_channels"].astype(int).unique()
        if len(channel_counts) != 1:
            raise ValueError("Channel count changes within this subject.")

        expected_channels = int(channel_counts[0])
        if standardizer.statistics().n_channels != expected_channels:
            raise ValueError(
                "Normalizer channel count does not match dataset."
            )

        categories = set(self.records["category"])
        if not categories.issubset(LABELS):
            raise ValueError("Unsupported category found in dataset.")

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int):
        if not isinstance(index, (int, np.integer)):
            raise TypeError("Dataset index must be an integer.")

        if index < 0 or index >= len(self.records):
            raise IndexError("Dataset index out of range.")

        row = self.records.iloc[index]
        record = _load_record(row, self.project_root)

        normalized = self.standardizer.transform(record.data)

        windows = create_windows(normalized)
        if windows.shape[0] != 1:
            raise AssertionError(
                "Expected exactly one full-clip window."
            )

        signal = torch.from_numpy(
            np.ascontiguousarray(windows[0], dtype=np.float32)
        )

        label = torch.tensor(
            LABELS[row["category"]],
            dtype=torch.float32,
        )

        event_id = row.get("event_id", None)
        if pd.isna(event_id):
            event_id = None

        metadata = {
            "subject": self.subject,
            "category": row["category"],
            "relative_path": row["relative_path"],
            "segment_id": int(row["segment_id"]),
            "event_id": event_id,
            "split": self.split,
            "sampling_rate_hz": float(row["sampling_rate_hz"]),
        }

        return {
            "signal": signal,
            "label": label,
            "metadata": metadata,
        }
