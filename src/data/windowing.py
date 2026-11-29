"""Temporal window utilities for EEG clips.

The current baseline preserves each approximately one-second MAT clip
as one example. Smaller windows are supported for future experiments,
but must be created independently within each source clip.
"""

from __future__ import annotations

import numpy as np


def create_windows(
    signal: np.ndarray,
    window_size: int | None = None,
    stride: int | None = None,
) -> np.ndarray:
    """Create temporal windows from one EEG clip.

    Args:
        signal: EEG array with shape [channels, samples].
        window_size: Samples per window. Defaults to the full clip length.
        stride: Step between windows. Defaults to window_size, so windows
            do not overlap.

    Returns:
        Array with shape [n_windows, channels, window_size].

    Notes:
        This function never combines separate source files.
        The default returns exactly one complete clip.
        Incomplete trailing samples are discarded only when an explicit
        smaller window and stride do not evenly cover the clip.
    """
    signal = np.asarray(signal)

    if signal.ndim != 2:
        raise ValueError(
            f"Expected [channels, samples], got shape {signal.shape}."
        )

    if signal.shape[0] == 0 or signal.shape[1] == 0:
        raise ValueError("EEG signal cannot have empty dimensions.")

    if not np.issubdtype(signal.dtype, np.number):
        raise TypeError("EEG signal must contain numeric values.")

    if np.iscomplexobj(signal):
        raise ValueError("Complex-valued EEG signals are not supported.")

    if not np.isfinite(signal).all():
        raise ValueError("EEG signal contains NaN or infinite values.")

    n_channels, n_samples = signal.shape

    if window_size is None:
        window_size = n_samples

    if not isinstance(window_size, (int, np.integer)) or window_size <= 0:
        raise ValueError("window_size must be a positive integer.")

    if window_size > n_samples:
        raise ValueError(
            f"window_size ({window_size}) exceeds clip length ({n_samples})."
        )

    if stride is None:
        stride = window_size

    if not isinstance(stride, (int, np.integer)) or stride <= 0:
        raise ValueError("stride must be a positive integer.")

    starts = range(0, n_samples - window_size + 1, stride)

    windows = np.stack(
        [signal[:, start:start + window_size] for start in starts],
        axis=0,
    )

    expected_shape = (len(starts), n_channels, window_size)
    if windows.shape != expected_shape:
        raise AssertionError(
            f"Unexpected window shape {windows.shape}; expected {expected_shape}."
        )

    return np.ascontiguousarray(windows)
