import random

import numpy as np
import pytest
import torch

from src.utils.reproducibility import set_global_seed


def test_python_numpy_and_torch_reproducibility():
    set_global_seed(42)

    python_first = random.random()
    numpy_first = np.random.random()
    torch_first = torch.rand(5)

    set_global_seed(42)

    assert random.random() == python_first
    assert np.random.random() == numpy_first
    torch.testing.assert_close(torch.rand(5), torch_first)


def test_different_seeds_change_random_sequences():
    set_global_seed(42)
    first = torch.rand(5)

    set_global_seed(43)
    second = torch.rand(5)

    assert not torch.equal(first, second)


def test_deterministic_mode_is_enabled():
    set_global_seed(42, deterministic=True)

    assert torch.are_deterministic_algorithms_enabled()
    assert torch.backends.cudnn.deterministic
    assert not torch.backends.cudnn.benchmark


def test_nondeterministic_mode_is_enabled():
    set_global_seed(42, deterministic=False)

    assert not torch.are_deterministic_algorithms_enabled()
    assert not torch.backends.cudnn.deterministic
    assert torch.backends.cudnn.benchmark


@pytest.mark.parametrize("seed", [-1, 2**32, 1.5, True])
def test_invalid_seed(seed):
    with pytest.raises((TypeError, ValueError)):
        set_global_seed(seed)


@pytest.mark.parametrize("value", [0, 1, None, "yes"])
def test_invalid_deterministic_argument(value):
    with pytest.raises(TypeError):
        set_global_seed(42, deterministic=value)


def test_seed_zero_is_valid():
    set_global_seed(0)
    first = torch.rand(3)

    set_global_seed(0)
    second = torch.rand(3)

    torch.testing.assert_close(first, second)
