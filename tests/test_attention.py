import pytest
import torch
import torch.nn as nn

from src.models.attention import MultiHeadSelfAttention


@pytest.mark.parametrize(
    "batch_size, sequence_length, d_model, num_heads",
    [
        (1, 40, 128, 4),
        (4, 40, 128, 4),
        (32, 40, 128, 4),
        (2, 16, 64, 8),
    ],
)
def test_attention_output_shape(
    batch_size, sequence_length, d_model, num_heads
):
    model = MultiHeadSelfAttention(
        d_model=d_model,
        num_heads=num_heads,
    )

    x = torch.randn(batch_size, sequence_length, d_model)
    output = model(x)

    assert output.shape == (batch_size, sequence_length, d_model)
    assert torch.isfinite(output).all()


def test_attention_weights_shape_and_normalization():
    model = MultiHeadSelfAttention(d_model=128, num_heads=4)
    model.eval()

    x = torch.randn(2, 40, 128)
    output, weights = model(x, return_attention=True)

    assert output.shape == (2, 40, 128)
    assert weights.shape == (2, 4, 40, 40)

    # Every query's attention distribution must sum to one.
    torch.testing.assert_close(
        weights.sum(dim=-1),
        torch.ones(2, 4, 40),
        atol=1e-6,
        rtol=1e-6,
    )


def test_attention_weights_are_finite_and_nonnegative():
    model = MultiHeadSelfAttention()
    model.eval()

    x = torch.randn(2, 40, 128)
    _, weights = model(x, return_attention=True)

    assert torch.isfinite(weights).all()
    assert torch.all(weights >= 0)


def test_attention_backward_pass():
    model = MultiHeadSelfAttention()
    x = torch.randn(2, 40, 128, requires_grad=True)

    output = model(x)
    loss = output.square().mean()
    loss.backward()

    assert x.grad is not None
    assert torch.isfinite(x.grad).all()

    for name, parameter in model.named_parameters():
        assert parameter.grad is not None, f"Missing gradient: {name}"
        assert torch.isfinite(parameter.grad).all(), name


def test_attention_parameter_count():
    model = MultiHeadSelfAttention(
        d_model=128,
        num_heads=4,
        bias=True,
    )

    expected = (128 * 384 + 384) + (128 * 128 + 128)

    assert sum(p.numel() for p in model.parameters()) == expected


def test_attention_supports_single_token():
    model = MultiHeadSelfAttention()
    x = torch.randn(1, 1, 128)

    output, weights = model(x, return_attention=True)

    assert output.shape == (1, 1, 128)
    assert weights.shape == (1, 4, 1, 1)


@pytest.mark.parametrize(
    "kwargs, error",
    [
        ({"d_model": 0}, ValueError),
        ({"d_model": -1}, ValueError),
        ({"num_heads": 0}, ValueError),
        ({"num_heads": -1}, ValueError),
        ({"d_model": 127, "num_heads": 4}, ValueError),
        ({"dropout": -0.1}, ValueError),
        ({"dropout": 1.0}, ValueError),
        ({"dropout": "0.1"}, TypeError),
    ],
)
def test_invalid_constructor_arguments(kwargs, error):
    with pytest.raises(error):
        MultiHeadSelfAttention(**kwargs)


@pytest.mark.parametrize(
    "x, error",
    [
        (torch.randn(128), ValueError),
        (torch.randn(2, 40, 64), ValueError),
        (torch.ones(2, 40, 128, dtype=torch.int64), TypeError),
        (torch.full((2, 40, 128), float("nan")), ValueError),
        (torch.full((2, 40, 128), float("inf")), ValueError),
        (torch.randn(0, 40, 128), ValueError),
        (torch.randn(2, 0, 128), ValueError),
    ],
)
def test_invalid_attention_inputs(x, error):
    model = MultiHeadSelfAttention()

    with pytest.raises(error):
        model(x)


def test_attention_rejects_non_tensor():
    model = MultiHeadSelfAttention()

    with pytest.raises(TypeError):
        model([[1.0, 2.0]])


def test_attention_does_not_use_forbidden_modules():
    model = MultiHeadSelfAttention()

    forbidden = (
        nn.MultiheadAttention,
        nn.Transformer,
        nn.TransformerEncoder,
        nn.TransformerDecoder,
    )

    for module in model.modules():
        assert not isinstance(module, forbidden)


def test_attention_dropout_is_disabled_in_eval_mode():
    model = MultiHeadSelfAttention(dropout=0.5)
    model.eval()

    x = torch.randn(2, 40, 128)

    first = model(x)
    second = model(x)

    torch.testing.assert_close(first, second)


def test_attention_is_reproducible_with_same_weights():
    torch.manual_seed(42)

    first_model = MultiHeadSelfAttention(dropout=0.0)
    second_model = MultiHeadSelfAttention(dropout=0.0)

    second_model.load_state_dict(first_model.state_dict())

    x = torch.randn(2, 40, 128)

    first = first_model(x)
    second = second_model(x)

    torch.testing.assert_close(first, second)
