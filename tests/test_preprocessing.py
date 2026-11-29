import numpy as np
import pytest

from src.data.preprocessing import ChannelStandardizer


def test_statistics_match_numpy():
    clips = [
        np.array([[1, 2, 3], [10, 20, 30]], dtype=np.float64),
        np.array([[4, 5, 6], [40, 50, 60]], dtype=np.float64),
    ]

    standardizer = ChannelStandardizer().fit(clips)
    stats = standardizer.statistics()

    combined = np.concatenate(clips, axis=1)

    np.testing.assert_allclose(stats.mean, combined.mean(axis=1))
    np.testing.assert_allclose(stats.scale, combined.std(axis=1))
    assert stats.n_clips == 2
    assert stats.n_samples == 6


def test_incremental_fit_matches_batch_fit():
    clips = [
        np.random.default_rng(1).normal(size=(3, 100)),
        np.random.default_rng(2).normal(size=(3, 75)),
        np.random.default_rng(3).normal(size=(3, 125)),
    ]

    batch = ChannelStandardizer().fit(clips).statistics()

    incremental = ChannelStandardizer()
    for clip in clips:
        incremental.partial_fit(clip)
    online = incremental.statistics()

    np.testing.assert_allclose(online.mean, batch.mean, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(online.scale, batch.scale, rtol=1e-12, atol=1e-12)


def test_transform_uses_training_statistics():
    training = [
        np.array([[1, 2, 3], [10, 20, 30]], dtype=np.float64),
        np.array([[4, 5, 6], [40, 50, 60]], dtype=np.float64),
    ]

    standardizer = ChannelStandardizer().fit(training)
    validation = np.array([[7, 8], [70, 80]], dtype=np.float64)

    transformed = standardizer.transform(validation)
    stats = standardizer.statistics()

    expected = (validation - stats.mean[:, None]) / stats.scale[:, None]

    np.testing.assert_allclose(transformed, expected.astype(np.float32))
    assert transformed.dtype == np.float32


def test_fit_transform_does_not_modify_original_data():
    clips = [
        np.array([[1, 2, 3], [10, 20, 30]], dtype=np.float64),
        np.array([[4, 5, 6], [40, 50, 60]], dtype=np.float64),
    ]
    originals = [clip.copy() for clip in clips]

    transformed = ChannelStandardizer().fit_transform(clips)

    for actual, original in zip(clips, originals):
        np.testing.assert_array_equal(actual, original)

    assert all(item.dtype == np.float32 for item in transformed)


def test_empty_training_data_raises_error():
    with pytest.raises(ValueError, match="empty"):
        ChannelStandardizer().fit([])


def test_transform_before_fit_raises_error():
    with pytest.raises(RuntimeError, match="not been fitted"):
        ChannelStandardizer().transform(np.ones((2, 10)))


def test_channel_count_mismatch_raises_error():
    standardizer = ChannelStandardizer().fit([
        np.array([[1, 2, 3], [4, 5, 6]], dtype=np.float64)
    ])

    with pytest.raises(ValueError, match="Channel count changed"):
        standardizer.partial_fit(np.ones((3, 10)))


def test_transform_channel_count_mismatch_raises_error():
    standardizer = ChannelStandardizer().fit([
        np.array([[1, 2, 3], [4, 5, 6]], dtype=np.float64)
    ])

    with pytest.raises(ValueError, match="Expected 2 channels"):
        standardizer.transform(np.ones((3, 10)))


def test_zero_variance_channel_raises_error():
    standardizer = ChannelStandardizer().fit([
        np.array([[1, 1, 1], [2, 4, 6]], dtype=np.float64)
    ])

    with pytest.raises(ValueError, match="variance"):
        standardizer.statistics()


@pytest.mark.parametrize(
    "bad_signal",
    [
        np.ones(10),
        np.empty((2, 0)),
        np.array([[1, 2], [3, np.nan]]),
        np.array([[1, 2], [3, np.inf]]),
        np.array([[1 + 2j, 2 + 3j], [3 + 4j, 4 + 5j]]),
    ],
)
def test_invalid_signal_raises_error(bad_signal):
    with pytest.raises((ValueError, TypeError)):
        ChannelStandardizer().partial_fit(bad_signal)


def test_partial_fit_rejects_empty_dataset_signal():
    with pytest.raises(ValueError, match="empty dimension"):
        ChannelStandardizer().partial_fit(np.empty((2, 0)))


def test_non_numeric_signal_raises_error():
    signal = np.array([["a", "b"], ["c", "d"]])

    with pytest.raises(TypeError, match="numeric"):
        ChannelStandardizer().partial_fit(signal)


def test_fit_transform_rejects_constant_channel():
    clips = [
        np.array([[1, 1, 1], [2, 3, 4]], dtype=np.float64)
    ]

    standardizer = ChannelStandardizer()

    with pytest.raises(ValueError, match="variance"):
        standardizer.fit_transform(clips)
