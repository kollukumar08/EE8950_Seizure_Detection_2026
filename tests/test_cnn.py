import pytest
import torch
from torch import nn

from src.models.cnn import CNNClassifier


@pytest.mark.parametrize(
    "channels,samples",
    [
        (16, 400),
        (72, 5000),
        (64, 5000),
        (36, 5000),
    ],
)
@pytest.mark.parametrize("batch_size", [1, 4])
def test_cnn_forward_shape(channels, samples, batch_size):
    model = CNNClassifier(in_channels=channels)
    x = torch.randn(batch_size, channels, samples)

    logits = model(x)

    assert logits.shape == (batch_size,)
    assert logits.dtype == torch.float32
    assert torch.isfinite(logits).all()


def test_cnn_supports_custom_architecture():
    model = CNNClassifier(
        in_channels=16,
        conv_channels=(16, 32),
        kernel_size=5,
        dropout=0.1,
        hidden_dim=32,
    )

    logits = model(torch.randn(2, 16, 400))

    assert logits.shape == (2,)


@pytest.mark.parametrize(
    "kwargs,error",
    [
        ({"in_channels": 0}, ValueError),
        ({"in_channels": -1}, ValueError),
        ({"in_channels": True}, TypeError),
        ({"in_channels": 16.5}, TypeError),
        ({"conv_channels": ()}, ValueError),
        ({"conv_channels": (32, 0)}, ValueError),
        ({"kernel_size": 4}, ValueError),
        ({"kernel_size": 0}, ValueError),
        ({"dropout": 1.0}, ValueError),
        ({"dropout": -0.1}, ValueError),
        ({"hidden_dim": 0}, ValueError),
    ],
)
def test_cnn_rejects_invalid_configuration(kwargs, error):
    configuration = {"in_channels": 16}
    configuration.update(kwargs)

    with pytest.raises(error):
        CNNClassifier(**configuration)


def test_cnn_rejects_invalid_input_shape():
    model = CNNClassifier(in_channels=16)

    with pytest.raises(ValueError, match="Expected input shape"):
        model(torch.randn(2, 400))


def test_cnn_rejects_wrong_channel_count():
    model = CNNClassifier(in_channels=16)

    with pytest.raises(ValueError, match="Expected 16 input channels"):
        model(torch.randn(2, 8, 400))


def test_cnn_rejects_integer_input():
    model = CNNClassifier(in_channels=16)

    with pytest.raises(TypeError, match="floating-point"):
        model(torch.ones(2, 16, 400, dtype=torch.int64))


def test_cnn_loss_and_gradients_are_finite():
    torch.manual_seed(42)

    model = CNNClassifier(in_channels=16)
    x = torch.randn(4, 16, 400)
    labels = torch.tensor([0.0, 1.0, 0.0, 1.0])

    logits = model(x)
    loss = nn.BCEWithLogitsLoss()(logits, labels)

    loss.backward()

    assert torch.isfinite(loss)
    assert all(
        parameter.grad is not None
        and torch.isfinite(parameter.grad).all()
        for parameter in model.parameters()
        if parameter.requires_grad
    )


def test_cnn_parameter_count_is_nonzero():
    model = CNNClassifier(in_channels=16)

    count = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    assert count > 0
