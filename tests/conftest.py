import json

import numpy as np
import pandas as pd
import pytest
from scipy.io import savemat


def _channel_struct():
    dtype = [("X.CH_01.", object), ("X.CH_02.", object)]
    channels = np.empty((1, 1), dtype=dtype)

    for name in channels.dtype.names:
        channels[name][0, 0] = np.array([], dtype=np.float64)

    return channels


def _write_mat(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    savemat(
        path,
        {
            "data": data,
            "freq": np.array([[5000.0]]),
            "channels": _channel_struct(),
        },
    )


@pytest.fixture
def synthetic_project(tmp_path):
    rows = []

    examples = [
        ("Dog_3", "train", "ictal", 1, 10.0),
        ("Dog_3", "train", "interictal", 2, 12.0),
        ("Dog_3", "validation", "ictal", 3, 14.0),
        ("Dog_3", "validation", "interictal", 4, 16.0),
        ("Patient_7", "train", "ictal", 1, 30.0),
        ("Patient_7", "train", "interictal", 2, 32.0),
        ("Patient_7", "validation", "ictal", 3, 34.0),
        ("Patient_7", "validation", "interictal", 4, 36.0),
        ("Dog_3", "test", "interictal", 5, 18.0),
    ]

    for subject, split, category, segment_id, value in examples:
        relative_path = (
            f"data/raw/{subject}/{subject}_{split}_{segment_id}.mat"
        )
        data = np.vstack(
            [
                np.full(100, value, dtype=np.float64)
                + np.linspace(-1.0, 1.0, 100),
                np.full(100, value * 2, dtype=np.float64)
                + np.linspace(-2.0, 2.0, 100),
            ]
        )
        _write_mat(tmp_path / relative_path, data)

        rows.append(
            {
                "subject": subject,
                "category": category,
                "relative_path": relative_path,
                "sampling_rate_hz": 5000.0,
                "n_channels": 2,
                "n_samples": 100,
                "channel_names_json": json.dumps(["CH_01", "CH_02"]),
                "split": split,
                "segment_id": segment_id,
                "event_id": None,
            }
        )

    manifest = pd.DataFrame(rows)
    return tmp_path, manifest
