import numpy as np
import pytest

from src.data.windowing import create_windows


def test_default_preserves_entire_clip():
    signal = np.arange(4 * 400, dtype=np.float32).reshape(4, 400)

    windows = create_windows(signal)

    assert windows.shape == (1, 4, 400)
    np.testing.assert_array_equal(windows[0], signal)


def test_non_overlapping_windows():
    signal = np.arange(2 * 100, dtype=np.float32).reshape(2, 100)

    windows = create_windows(signal, window_size=25)

    assert windows.shape == (4, 2, 25)
    np.testing.assert_array_equal(windows[0], signal[:, :25])
    np.testing.assert_array_equal(windows[1], signal[:, 25:50])
    np.testing.assert_array_equal(windows[2], signal[:, 50:75])
    np.testing.assert_array_equal(windows[3], signal[:, 75:100])


def test_overlapping_windows():
    signal = np.arange(100, dtype=np.float32).reshape(1, 100)

    windows = create_windows(
        signal,
        window_size=40,
        stride=20,
    )

    assert windows.shape == (4, 1, 40)
    np.testing.assert_array_equal(windows[0, 0], signal[0, 0:40])
    np.testing.assert_array_equal(windows[1, 0], signal[0, 20:60])
    np.testing.assert_array_equal(windows[2, 0], signal[0, 40:80])
    np.testing.assert_array_equal(windows[3, 0], signal[0, 60:100])


def test_incomplete_trailing_samples_are_not_padded():
    signal = np.arange(95, dtype=np.float32).reshape(1, 95)

    windows = create_windows(signal, window_size=30, stride=30)

    assert windows.shape == (3, 1, 30)


def test_returns_contiguous_array():
    signal = np.arange(200, dtype=np.float32).reshape(2, 100)

    windows = create_windows(signal, window_size=20, stride=10)

    assert windows.flags["C_CONTIGUOUS"]


@pytest.mark.parametrize(
    "signal",
    [
        np.zeros(100),
        np.zeros((2, 3, 4)),
        np.empty((0, 10)),
        np.empty((2, 0)),
    ],
)
def test_rejects_invalid_shapes(signal):
    with pytest.raises(ValueError):
        create_windows(signal)


def test_rejects_non_numeric_signal():
    signal = np.array([["a", "b"]])

    with pytest.raises(TypeError):
        create_windows(signal)


def test_rejects_complex_signal():
    signal = np.ones((2, 10), dtype=np.complex64)

    with pytest.raises(ValueError, match="Complex"):
        create_windows(signal)


@pytest.mark.parametrize("bad_value", [np.nan, np.inf, -np.inf])
def test_rejects_non_finite_signal(bad_value):
    signal = np.ones((2, 10), dtype=np.float32)
    signal[0, 0] = bad_value

    with pytest.raises(ValueError, match="NaN or infinite"):
        create_windows(signal)


def test_rejects_window_larger_than_clip():
    signal = np.ones((2, 100))

    with pytest.raises(ValueError, match="exceeds clip length"):
        create_windows(signal, window_size=101)


@pytest.mark.parametrize("window_size", [0, -1, 2.5])
def test_rejects_invalid_window_size(window_size):
    signal = np.ones((2, 100))

    with pytest.raises(ValueError, match="window_size"):
        create_windows(signal, window_size=window_size)


@pytest.mark.parametrize("stride", [0, -1, 2.5])
def test_rejects_invalid_stride(stride):
    signal = np.ones((2, 100))

    with pytest.raises(ValueError, match="stride"):
        create_windows(signal, window_size=20, stride=stride)
