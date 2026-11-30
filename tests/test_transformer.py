import pytest
import torch
import torch.nn as nn

from src.models.transformer import (
    EEGTransformerClassifier,
    TransformerEncoderLayer,
)


SUBJECT_CONFIGS = [
    ("Dog_3", 16, 400, 10),
    ("Patient_4", 72, 5000, 125),
    ("Patient_5", 64, 5000, 125),
    ("Patient_7", 36, 5000, 125),
]


@pytest.mark.parametrize(
    "subject, channels, samples, patch_size",
    SUBJECT_CONFIGS,
)
def test_transformer_subject_output_shape(
    subject, channels, samples, patch_size
):
    model = EEGTransformerClassifier(
        in_channels=channels,
        patch_size=patch_size,
    )

    x = torch.randn(2, channels, samples)
    logits = model(x)

    assert logits.shape == (2,), subject
    assert torch.isfinite(logits).all()


@pytest.mark.parametrize(
    "batch_size, channels, samples, patch_size",
    [
        (1, 16, 400, 10),
        (4, 72, 5000, 125),
        (32, 64, 5000, 125),
    ],
)
def test_transformer_batch_sizes(
    batch_size, channels, samples, patch_size
):
    model = EEGTransformerClassifier(
        in_channels=channels,
        patch_size=patch_size,
    )

    x = torch.randn(batch_size, channels, samples)
    logits = model(x)

    assert logits.shape == (batch_size,)


def test_transformer_attention_map_shapes():
    model = EEGTransformerClassifier(
        in_channels=72,
        patch_size=125,
    )
    model.eval()

    x = torch.randn(2, 72, 5000)
    logits, attention_maps = model(x, return_attention=True)

    assert logits.shape == (2,)
    assert len(attention_maps) == 3

    for weights in attention_maps:
        assert weights.shape == (2, 4, 40, 40)
        assert torch.isfinite(weights).all()

        torch.testing.assert_close(
            weights.sum(dim=-1),
            torch.ones(2, 4, 40),
            atol=1e-6,
            rtol=1e-6,
        )


def test_transformer_learned_position_encoding():
    model = EEGTransformerClassifier(
        in_channels=16,
        patch_size=10,
        positional_encoding="learned",
    )

    assert isinstance(model.position_embedding, nn.Parameter)
    assert model.position_embedding.shape == (1, 40, 128)
    assert model.sinusoidal_encoding is None


def test_transformer_sinusoidal_position_encoding():
    model = EEGTransformerClassifier(
        in_channels=16,
        patch_size=10,
        positional_encoding="sinusoidal",
    )

    assert model.position_embedding is None
    assert model.sinusoidal_encoding.shape == (1, 40, 128)

    assert "sinusoidal_encoding" in dict(model.named_buffers())


def test_sinusoidal_encoding_has_expected_values():
    model = EEGTransformerClassifier(
        in_channels=16,
        patch_size=10,
        d_model=4,
        num_heads=2,
        num_encoder_layers=1,
        feedforward_dim=8,
        max_tokens=4,
        positional_encoding="sinusoidal",
    )

    encoding = model.sinusoidal_encoding[0]

    assert encoding[0, 0].item() == pytest.approx(0.0)
    assert encoding[0, 1].item() == pytest.approx(1.0)
    assert encoding[0, 2].item() == pytest.approx(0.0)
    assert encoding[0, 3].item() == pytest.approx(1.0)


def test_transformer_backward_pass():
    model = EEGTransformerClassifier(
        in_channels=16,
        patch_size=10,
    )

    x = torch.randn(2, 16, 400, requires_grad=True)
    labels = torch.tensor([0.0, 1.0])

    logits = model(x)
    loss = nn.BCEWithLogitsLoss()(logits, labels)
    loss.backward()

    assert x.grad is not None
    assert torch.isfinite(x.grad).all()

    for name, parameter in model.named_parameters():
        assert parameter.grad is not None, f"Missing gradient: {name}"
        assert torch.isfinite(parameter.grad).all(), name


def test_sinusoidal_transformer_backward_pass():
    model = EEGTransformerClassifier(
        in_channels=16,
        patch_size=10,
        positional_encoding="sinusoidal",
    )

    x = torch.randn(2, 16, 400)
    logits = model(x)
    logits.sum().backward()

    for name, parameter in model.named_parameters():
        assert parameter.grad is not None, f"Missing gradient: {name}"


def test_transformer_encoder_layer_shape():
    layer = TransformerEncoderLayer(
        d_model=128,
        num_heads=4,
        feedforward_dim=256,
    )

    x = torch.randn(2, 40, 128)
    output = layer(x)

    assert output.shape == x.shape


def test_transformer_encoder_returns_attention():
    layer = TransformerEncoderLayer()
    x = torch.randn(2, 40, 128)

    output, weights = layer(x, return_attention=True)

    assert output.shape == (2, 40, 128)
    assert weights.shape == (2, 4, 40, 40)


def test_transformer_uses_expected_encoder_depth():
    model = EEGTransformerClassifier(
        in_channels=72,
        patch_size=125,
        num_encoder_layers=3,
    )

    assert len(model.encoder_layers) == 3


def test_transformer_classifier_outputs_logits_not_probabilities():
    model = EEGTransformerClassifier(
        in_channels=16,
        patch_size=10,
    )

    x = torch.randn(4, 16, 400)
    logits = model(x)

    assert logits.shape == (4,)
    assert torch.isfinite(logits).all()

    # The model must not apply sigmoid internally.
    assert model.classifier[-1].out_features == 1


@pytest.mark.parametrize(
    "kwargs, error",
    [
        ({"in_channels": 0, "patch_size": 10}, ValueError),
        ({"in_channels": 16, "patch_size": 0}, ValueError),
        ({"in_channels": 16, "patch_size": 10, "d_model": 0}, ValueError),
        ({"in_channels": 16, "patch_size": 10, "num_heads": 0}, ValueError),
        ({"in_channels": 16, "patch_size": 10, "num_encoder_layers": 0}, ValueError),
        ({"in_channels": 16, "patch_size": 10, "feedforward_dim": 0}, ValueError),
        ({"in_channels": 16, "patch_size": 10, "hidden_dim": 0}, ValueError),
        ({"in_channels": 16, "patch_size": 10, "max_tokens": 0}, ValueError),
        ({"in_channels": 16, "patch_size": 10, "d_model": 127}, ValueError),
        ({"in_channels": 16, "patch_size": 10, "positional_encoding": "unknown"}, ValueError),
        ({"in_channels": 16, "patch_size": 10, "dropout": -0.1}, ValueError),
        ({"in_channels": 16, "patch_size": 10, "dropout": 1.0}, ValueError),
        ({"in_channels": 16, "patch_size": 10, "dropout": "0.1"}, TypeError),
        ({"in_channels": 16.0, "patch_size": 10}, TypeError),
        ({"in_channels": 16, "patch_size": 10, "d_model": 127,
          "num_heads": 4}, ValueError),
        ({"in_channels": 16, "patch_size": 10, "d_model": 127,
          "num_heads": 1, "positional_encoding": "sinusoidal"}, ValueError),
    ],
)
def test_invalid_transformer_constructor_arguments(kwargs, error):
    with pytest.raises(error):
        EEGTransformerClassifier(**kwargs)


@pytest.mark.parametrize(
    "x, error",
    [
        (torch.randn(16, 400), ValueError),
        (torch.randn(2, 8, 400), ValueError),
        (torch.randn(2, 16, 401), ValueError),
        (torch.randn(2, 16, 800), ValueError),
        (torch.ones(2, 16, 400, dtype=torch.int64), TypeError),
        (torch.full((2, 16, 400), float("nan")), ValueError),
        (torch.full((2, 16, 400), float("inf")), ValueError),
        (torch.randn(0, 16, 400), ValueError),
        (torch.randn(2, 16, 0), ValueError),
    ],
)
def test_invalid_transformer_inputs(x, error):
    model = EEGTransformerClassifier(
        in_channels=16,
        patch_size=10,
    )

    with pytest.raises(error):
        model(x)


def test_transformer_rejects_non_tensor():
    model = EEGTransformerClassifier(
        in_channels=16,
        patch_size=10,
    )

    with pytest.raises(TypeError):
        model([[1.0, 2.0]])


def test_transformer_does_not_use_builtin_attention():
    model = EEGTransformerClassifier(
        in_channels=16,
        patch_size=10,
    )

    forbidden = (
        nn.MultiheadAttention,
        nn.Transformer,
        nn.TransformerEncoder,
        nn.TransformerDecoder,
    )

    for module in model.modules():
        assert not isinstance(module, forbidden)


def test_transformer_eval_mode_is_reproducible():
    model = EEGTransformerClassifier(
        in_channels=16,
        patch_size=10,
        dropout=0.5,
    )
    model.eval()

    x = torch.randn(2, 16, 400)

    first = model(x)
    second = model(x)

    torch.testing.assert_close(first, second)


def test_transformer_parameter_count_is_positive():
    model = EEGTransformerClassifier(
        in_channels=72,
        patch_size=125,
    )

    parameter_count = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    assert parameter_count > 0
