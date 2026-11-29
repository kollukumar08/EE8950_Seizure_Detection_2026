"""Leakage-safe preprocessing utilities for EEG clips.

Initial baseline:
- No filtering.
- No resampling.
- Preserve subject-specific channel order.
- Fit per-channel standardization on training data only.
- Apply the fitted statistics unchanged to validation and test clips.

Signal arrays use [channels, samples] layout.
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class NormalizationStats:
    """Training-set per-channel normalization statistics."""

    mean: np.ndarray
    scale: np.ndarray
    n_clips: int
    n_samples: int

    @property
    def n_channels(self) -> int:
        return int(self.mean.size)


class ChannelStandardizer:
    """Incremental per-channel standardization fitted on training clips.

    Statistics are accumulated across clips and time samples. Each channel
    receives one mean and one standard deviation, shared across all clips.
    """

    def __init__(self, variance_epsilon: float = 1e-12) -> None:
        if not np.isfinite(variance_epsilon) or variance_epsilon < 0:
            raise ValueError("variance_epsilon must be finite and non-negative.")

        self.variance_epsilon = float(variance_epsilon)
        self._count = 0
        self._mean: np.ndarray | None = None
        self._m2: np.ndarray | None = None
        self._n_clips = 0

    @property
    def fitted(self) -> bool:
        return self._count > 0

    def partial_fit(self, data: np.ndarray) -> "ChannelStandardizer":
        """Update statistics with one training clip of shape [C, T]."""

        signal = _validate_signal(data)

        if self._mean is None:
            self._mean = np.zeros(signal.shape[0], dtype=np.float64)
            self._m2 = np.zeros(signal.shape[0], dtype=np.float64)
        elif signal.shape[0] != self._mean.size:
            raise ValueError(
                "Channel count changed while fitting: "
                f"expected {self._mean.size}, received {signal.shape[0]}."
            )

        batch_count = signal.shape[1]
        batch_mean = signal.mean(axis=1, dtype=np.float64)
        centered = signal - batch_mean[:, None]
        batch_m2 = np.sum(centered * centered, axis=1, dtype=np.float64)

        if self._count == 0:
            self._mean[:] = batch_mean
            self._m2[:] = batch_m2
            self._count = batch_count
        else:
            total = self._count + batch_count
            delta = batch_mean - self._mean

            self._mean += delta * (batch_count / total)
            self._m2 += (
                batch_m2
                + delta * delta * self._count * batch_count / total
            )
            self._count = total

        self._n_clips += 1
        return self

    def fit(self, training_clips) -> "ChannelStandardizer":
        """Fit from an iterable of training clips only."""

        self._count = 0
        self._mean = None
        self._m2 = None
        self._n_clips = 0

        for clip in training_clips:
            self.partial_fit(clip)

        if not self.fitted:
            raise ValueError("Cannot fit normalization on an empty dataset.")

        return self

    def statistics(self) -> NormalizationStats:
        """Return population mean and standard deviation."""

        if not self.fitted or self._mean is None or self._m2 is None:
            raise RuntimeError("Standardizer has not been fitted.")

        variance = self._m2 / self._count

        if not np.isfinite(variance).all():
            raise ValueError("Non-finite training variance encountered.")

        if np.any(variance <= self.variance_epsilon):
            bad = np.flatnonzero(variance <= self.variance_epsilon).tolist()
            raise ValueError(
                "Zero or near-zero variance in channel(s): "
                f"{bad}. Inspect these channels before training."
            )

        scale = np.sqrt(variance)

        return NormalizationStats(
            mean=self._mean.copy(),
            scale=scale,
            n_clips=self._n_clips,
            n_samples=self._count,
        )

    def transform(self, data: np.ndarray) -> np.ndarray:
        """Standardize a clip using training-fitted statistics."""

        signal = _validate_signal(data)
        stats = self.statistics()

        if signal.shape[0] != stats.n_channels:
            raise ValueError(
                f"Expected {stats.n_channels} channels, "
                f"received {signal.shape[0]}."
            )

        transformed = (
            signal - stats.mean[:, None]
        ) / stats.scale[:, None]

        if not np.isfinite(transformed).all():
            raise ValueError("Normalization produced non-finite values.")

        return transformed.astype(np.float32, copy=False)

    def fit_transform(self, training_clips) -> list[np.ndarray]:
        """Fit on training clips and return their normalized copies."""

        clips = [_validate_signal(clip) for clip in training_clips]

        if not clips:
            raise ValueError("Cannot fit normalization on an empty dataset.")

        self.fit(clips)
        return [self.transform(clip) for clip in clips]


def _validate_signal(data: np.ndarray) -> np.ndarray:
    """Validate a numeric, finite EEG array with [channels, samples] layout."""

    signal = np.asarray(data)

    if signal.ndim != 2:
        raise ValueError(
            f"Expected [channels, samples] 2D data, got {signal.shape}."
        )

    if signal.shape[0] == 0 or signal.shape[1] == 0:
        raise ValueError("EEG signal cannot have an empty dimension.")

    if not np.issubdtype(signal.dtype, np.number):
        raise TypeError("EEG signal must be numeric.")

    if np.iscomplexobj(signal):
        raise TypeError("Complex-valued EEG signals are unsupported.")

    if not np.isfinite(signal).all():
        raise ValueError("EEG signal contains NaN or infinity.")

    return np.asarray(signal, dtype=np.float64)
