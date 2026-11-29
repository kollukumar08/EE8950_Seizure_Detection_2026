from dataclasses import dataclass
from pathlib import Path
import re

import numpy as np
from scipy.io import loadmat


@dataclass
class EEGRecord:
    """One EEG clip loaded from a MATLAB MAT file."""

    data: np.ndarray
    sampling_rate: float
    channel_names: list[str]
    latency: float | None
    source_path: str

    @property
    def n_channels(self) -> int:
        return self.data.shape[0]

    @property
    def n_samples(self) -> int:
        return self.data.shape[1]

    @property
    def duration_seconds(self) -> float:
        return self.n_samples / self.sampling_rate


def _extract_channel_names(channel_array: np.ndarray) -> list[str]:
    """Extract and normalize channel names from a MATLAB struct."""

    if channel_array.size != 1:
        raise ValueError(
            "Expected a scalar MATLAB channel structure, "
            f"received array shape {channel_array.shape}."
        )

    channel_struct = channel_array.item()
    names = getattr(channel_struct, "_fieldnames", None)

    if not names:
        raise ValueError("MATLAB channel structure contains no fields.")

    normalized = []

    for name in names:
        # Remove only the MATLAB-generated wrapper.
        clean_name = re.sub(r"^X\.", "", name)
        clean_name = re.sub(r"\.$", "", clean_name)

        if not clean_name:
            raise ValueError(f"Invalid channel name: {name!r}")

        normalized.append(clean_name)

    if len(normalized) != len(set(normalized)):
        raise ValueError("Duplicate channel names detected.")

    return normalized


def load_eeg_mat(
    path: str | Path,
    expected_channels: int | None = None,
    expected_samples: int | None = None,
    expected_sampling_rate: float | None = None,
    sampling_rate_tolerance: float = 1e-5,
) -> EEGRecord:
    """
    Load and validate one EEG clip.

    Signal orientation is preserved as:
        [channels, samples]

    Original signal values are retained as float64.
    """

    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(f"MAT file not found: {path}")

    if path.suffix.lower() != ".mat":
        raise ValueError(f"Expected a .mat file, received: {path.suffix}")

    mat = loadmat(
        path,
        squeeze_me=False,
        struct_as_record=False,
    )

    required = {"data", "freq", "channels"}
    missing = required.difference(mat)

    if missing:
        raise ValueError(
            f"{path}: missing required MATLAB variables: {sorted(missing)}"
        )

    signal = np.asarray(mat["data"])

    if signal.ndim != 2:
        raise ValueError(
            f"{path}: expected 2D EEG data, received shape {signal.shape}"
        )

    if not np.issubdtype(signal.dtype, np.number):
        raise TypeError(f"{path}: EEG data must be numeric.")

    if np.iscomplexobj(signal):
        raise TypeError(f"{path}: complex-valued EEG data is unsupported.")

    if not np.isfinite(signal).all():
        raise ValueError(f"{path}: EEG data contains NaN or infinity.")

    if signal.shape[0] == 0 or signal.shape[1] == 0:
        raise ValueError(f"{path}: EEG data has an empty dimension.")

    signal = np.asarray(signal, dtype=np.float64)

    frequency_array = np.asarray(mat["freq"])

    if frequency_array.size != 1:
        raise ValueError(
            f"{path}: expected one sampling frequency value."
        )

    sampling_rate = float(frequency_array.item())

    if not np.isfinite(sampling_rate) or sampling_rate <= 0:
        raise ValueError(
            f"{path}: invalid sampling frequency {sampling_rate}."
        )

    channel_names = _extract_channel_names(mat["channels"])

    if len(channel_names) != signal.shape[0]:
        raise ValueError(
            f"{path}: channel metadata count ({len(channel_names)}) "
            f"does not match signal channels ({signal.shape[0]})."
        )

    if expected_channels is not None:
        if signal.shape[0] != expected_channels:
            raise ValueError(
                f"{path}: expected {expected_channels} channels, "
                f"received {signal.shape[0]}."
            )

    if expected_samples is not None:
        if signal.shape[1] != expected_samples:
            raise ValueError(
                f"{path}: expected {expected_samples} samples, "
                f"received {signal.shape[1]}."
            )

    if expected_sampling_rate is not None:
        if not np.isclose(
            sampling_rate,
            expected_sampling_rate,
            rtol=sampling_rate_tolerance,
            atol=sampling_rate_tolerance,
        ):
            raise ValueError(
                f"{path}: expected sampling rate "
                f"{expected_sampling_rate}, received {sampling_rate}."
            )

    latency = None

    if "latency" in mat:
        latency_array = np.asarray(mat["latency"])

        if latency_array.size != 1:
            raise ValueError(
                f"{path}: latency must contain exactly one value."
            )

        latency = float(latency_array.item())

        if not np.isfinite(latency):
            raise ValueError(f"{path}: latency is not finite.")

    return EEGRecord(
        data=signal,
        sampling_rate=sampling_rate,
        channel_names=channel_names,
        latency=latency,
        source_path=str(path),
    )
