"""Compact temporal CNN for binary EEG seizure classification."""

import torch
from torch import nn


class CNNClassifier(nn.Module):
    """Classify one EEG clip using temporal Conv1D feature extraction.

    Input:
        Float tensor with shape [batch, channels, samples].

    Output:
        Raw seizure logits with shape [batch].
        Apply sigmoid only when probabilities are required.
    """

    def __init__(
        self,
        in_channels: int,
        conv_channels: tuple[int, ...] = (32, 64, 128),
        kernel_size: int = 7,
        dropout: float = 0.3,
        hidden_dim: int = 64,
    ) -> None:
        super().__init__()

        if isinstance(in_channels, bool) or not isinstance(in_channels, int):
            raise TypeError("in_channels must be an integer.")
        if in_channels <= 0:
            raise ValueError("in_channels must be positive.")

        if not isinstance(conv_channels, (tuple, list)) or not conv_channels:
            raise ValueError("conv_channels must be a non-empty tuple or list.")
        if any(
            isinstance(value, bool) or not isinstance(value, int) or value <= 0
            for value in conv_channels
        ):
            raise ValueError("Every convolution channel size must be a positive integer.")

        if isinstance(kernel_size, bool) or not isinstance(kernel_size, int):
            raise TypeError("kernel_size must be an integer.")
        if kernel_size <= 0 or kernel_size % 2 == 0:
            raise ValueError("kernel_size must be a positive odd integer.")

        if not isinstance(dropout, (int, float)) or isinstance(dropout, bool):
            raise TypeError("dropout must be numeric.")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1).")

        if isinstance(hidden_dim, bool) or not isinstance(hidden_dim, int):
            raise TypeError("hidden_dim must be an integer.")
        if hidden_dim <= 0:
            raise ValueError("hidden_dim must be positive.")

        blocks = []
        current_channels = in_channels

        for output_channels in conv_channels:
            blocks.extend(
                [
                    nn.Conv1d(
                        current_channels,
                        output_channels,
                        kernel_size=kernel_size,
                        stride=1,
                        padding="same",
                        bias=False,
                    ),
                    nn.BatchNorm1d(output_channels),
                    nn.GELU(),
                    nn.Dropout1d(p=float(dropout)),
                ]
            )
            current_channels = output_channels

        self.feature_extractor = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool1d(1)

        self.classifier = nn.Sequential(
            nn.Flatten(start_dim=1),
            nn.Linear(current_channels, hidden_dim),
            nn.GELU(),
            nn.Dropout(p=float(dropout)),
            nn.Linear(hidden_dim, 1),
        )

        self.in_channels = in_channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not isinstance(x, torch.Tensor):
            raise TypeError("Input must be a torch.Tensor.")

        if x.ndim != 3:
            raise ValueError(
                f"Expected input shape [batch, channels, samples], got {tuple(x.shape)}."
            )

        if x.shape[0] <= 0 or x.shape[2] <= 0:
            raise ValueError("Batch size and number of samples must be positive.")

        if x.shape[1] != self.in_channels:
            raise ValueError(
                f"Expected {self.in_channels} input channels, got {x.shape[1]}."
            )

        if not x.is_floating_point():
            raise TypeError("Input signal must have a floating-point dtype.")

        features = self.feature_extractor(x)
        pooled = self.pool(features)
        logits = self.classifier(pooled)

        return logits.squeeze(-1)
