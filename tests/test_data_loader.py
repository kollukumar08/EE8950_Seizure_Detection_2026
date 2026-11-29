from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.io import loadmat, savemat

from src.data.mat_loader import load_eeg_mat


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = PROJECT_ROOT / "data/interim/dataset_manifest.csv"


@pytest.fixture(scope="module")
def manifest():
    return pd.read_csv(MANIFEST_PATH)


@pytest.mark.parametrize(
    "subject",
    ["Dog_3", "Patient_4", "Patient_5", "Patient_7"],
)
@pytest.mark.parametrize(
    "category",
    ["ictal", "interictal", "test"],
)
def test_load_real_mat_files(manifest, subject, category):
    rows = manifest[
        (manifest["subject"] == subject)
        & (manifest["category"] == category)
    ]

    assert not rows.empty

    row = rows.iloc[0]

    record = load_eeg_mat(
        PROJECT_ROOT / row["relative_path"],
        expected_channels=int(row["n_channels"]),
        expected_samples=int(row["n_samples"]),
        expected_sampling_rate=float(row["sampling_rate_hz"]),
    )

    assert record.data.ndim == 2
    assert record.data.shape == (
        int(row["n_channels"]),
        int(row["n_samples"]),
    )
    assert record.data.dtype == np.float64
    assert np.isfinite(record.data).all()
    assert len(record.channel_names) == record.n_channels
    assert len(set(record.channel_names)) == record.n_channels
    assert record.sampling_rate > 0
    assert record.duration_seconds > 0

    if category == "ictal":
        assert record.latency is not None
        assert np.isfinite(record.latency)
    else:
        assert record.latency is None


def _channel_struct(count=2):
    """Create a MATLAB-compatible structured channel array."""
    dtype = [(f"X.CH_{i:02d}.", object) for i in range(1, count + 1)]
    channels = np.empty((1, 1), dtype=dtype)

    for name in channels.dtype.names:
        channels[name][0, 0] = np.array([], dtype=np.float64)

    return channels


def _write_valid_mat(path, data=None, freq=5000.0, channels=None):
    if data is None:
        data = np.ones((2, 100), dtype=np.float64)

    if channels is None:
        channels = _channel_struct(2)

    savemat(
        path,
        {
            "data": data,
            "freq": np.array([[freq]], dtype=np.float64),
            "channels": channels,
        },
    )


def test_missing_file_raises_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_eeg_mat(tmp_path / "missing.mat")


def test_wrong_extension_raises_error(tmp_path):
    path = tmp_path / "record.txt"
    path.write_text("not a MAT file")

    with pytest.raises(ValueError, match="Expected a .mat file"):
        load_eeg_mat(path)


def test_missing_required_variable_raises_error(tmp_path):
    path = tmp_path / "missing_variable.mat"
    savemat(path, {"data": np.ones((2, 100)), "freq": [[5000.0]]})

    with pytest.raises(ValueError, match="missing required MATLAB variables"):
        load_eeg_mat(path)


def test_non_2d_signal_raises_error(tmp_path):
    path = tmp_path / "one_dimensional.mat"
    savemat(
        path,
        {
            "data": np.ones((1, 2, 100)),
            "freq": [[5000.0]],
            "channels": _channel_struct(),
        },
    )

    with pytest.raises(ValueError, match="expected 2D EEG data"):
        load_eeg_mat(path)


@pytest.mark.parametrize(
    "bad_data",
    [
        np.full((2, 100), np.nan),
        np.full((2, 100), np.inf),
        np.full((2, 100), -np.inf),
    ],
)
def test_non_finite_signal_raises_error(tmp_path, bad_data):
    path = tmp_path / "non_finite.mat"
    _write_valid_mat(path, data=bad_data)

    with pytest.raises(ValueError, match="NaN or infinity"):
        load_eeg_mat(path)


def test_complex_signal_raises_error(tmp_path):
    path = tmp_path / "complex.mat"
    _write_valid_mat(path, data=np.ones((2, 100), dtype=np.complex128))

    with pytest.raises(TypeError, match="complex-valued"):
        load_eeg_mat(path)


@pytest.mark.parametrize("bad_frequency", [0.0, -1.0, np.nan, np.inf])
def test_invalid_sampling_rate_raises_error(tmp_path, bad_frequency):
    path = tmp_path / "bad_frequency.mat"
    _write_valid_mat(path, freq=bad_frequency)

    with pytest.raises(ValueError, match="invalid sampling frequency"):
        load_eeg_mat(path)


def test_expected_channel_mismatch_raises_error(tmp_path):
    path = tmp_path / "channel_mismatch.mat"
    _write_valid_mat(path)

    with pytest.raises(ValueError, match="expected 3 channels"):
        load_eeg_mat(path, expected_channels=3)


def test_expected_sample_mismatch_raises_error(tmp_path):
    path = tmp_path / "sample_mismatch.mat"
    _write_valid_mat(path)

    with pytest.raises(ValueError, match="expected 200 samples"):
        load_eeg_mat(path, expected_samples=200)


def test_expected_frequency_mismatch_raises_error(tmp_path):
    path = tmp_path / "frequency_mismatch.mat"
    _write_valid_mat(path)

    with pytest.raises(ValueError, match="expected sampling rate"):
        load_eeg_mat(path, expected_sampling_rate=256.0)


def test_signal_orientation_and_channel_names(tmp_path):
    path = tmp_path / "valid.mat"
    signal = np.arange(200, dtype=np.float64).reshape(2, 100)
    _write_valid_mat(path, data=signal)

    record = load_eeg_mat(path)

    assert record.data.shape == (2, 100)
    np.testing.assert_array_equal(record.data, signal)
    assert record.channel_names == ["CH_01", "CH_02"]
    assert record.n_channels == 2
    assert record.n_samples == 100
    assert record.duration_seconds == pytest.approx(0.02)


def test_channel_count_mismatch_raises_error(tmp_path):
    path = tmp_path / "bad_channels.mat"

    channels = _channel_struct(1)
    _write_valid_mat(path, channels=channels)

    with pytest.raises(ValueError, match="channel metadata count"):
        load_eeg_mat(path)


def test_non_finite_latency_raises_error(tmp_path):
    path = tmp_path / "bad_latency.mat"

    savemat(
        path,
        {
            "data": np.ones((2, 100), dtype=np.float64),
            "freq": [[5000.0]],
            "channels": _channel_struct(2),
            "latency": [[np.nan]],
        },
    )

    with pytest.raises(ValueError, match="latency is not finite"):
        load_eeg_mat(path)
