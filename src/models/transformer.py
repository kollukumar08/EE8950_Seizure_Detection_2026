"""Custom Transformer classifier for EEG seizure detection."""

import math

import torch
import torch.nn as nn

from src.models.attention import MultiHeadSelfAttention


class TransformerEncoderLayer(nn.Module):
    """Pre-LayerNorm Transformer encoder layer."""

    def __init__(
        self,
        d_model: int = 128,
        num_heads: int = 4,
        feedforward_dim: int = 256,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()

        if not isinstance(feedforward_dim, int) or isinstance(feedforward_dim, bool):
            raise TypeError("feedforward_dim must be an integer.")

        if feedforward_dim <= 0:
            raise ValueError("feedforward_dim must be positive.")

        self.norm1 = nn.LayerNorm(d_model)

        self.attention = MultiHeadSelfAttention(
            d_model=d_model,
            num_heads=num_heads,
            dropout=dropout,
        )

        self.norm2 = nn.LayerNorm(d_model)

        self.feedforward = nn.Sequential(
            nn.Linear(d_model, feedforward_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(feedforward_dim, d_model),
        )

        self.residual_dropout1 = nn.Dropout(dropout)
        self.residual_dropout2 = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, return_attention: bool = False):
        """Apply attention and feed-forward residual blocks."""

        normalized = self.norm1(x)

        if return_attention:
            attention_output, attention_weights = self.attention(
                normalized,
                return_attention=True,
            )
        else:
            attention_output = self.attention(normalized)

        x = x + self.residual_dropout1(attention_output)

        feedforward_output = self.feedforward(self.norm2(x))
        x = x + self.residual_dropout2(feedforward_output)

        if return_attention:
            return x, attention_weights

        return x


class EEGTransformerClassifier(nn.Module):
    """Transformer-based binary EEG seizure classifier.

    Expected input:
        [batch, channels, samples]

    Output:
        Raw logits with shape [batch].

    The model supports learned and sinusoidal positional encodings.
    """

    def __init__(
        self,
        in_channels: int,
        patch_size: int,
        d_model: int = 128,
        num_heads: int = 4,
        num_encoder_layers: int = 3,
        feedforward_dim: int = 256,
        dropout: float = 0.1,
        positional_encoding: str = "learned",
        max_tokens: int = 40,
        hidden_dim: int = 64,
    ) -> None:
        super().__init__()

        integer_parameters = {
            "in_channels": in_channels,
            "patch_size": patch_size,
            "d_model": d_model,
            "num_heads": num_heads,
            "num_encoder_layers": num_encoder_layers,
            "feedforward_dim": feedforward_dim,
            "max_tokens": max_tokens,
            "hidden_dim": hidden_dim,
        }

        for name, value in integer_parameters.items():
            if not isinstance(value, int) or isinstance(value, bool):
                raise TypeError(f"{name} must be an integer.")
            if value <= 0:
                raise ValueError(f"{name} must be positive.")

        if d_model % num_heads != 0:
            raise ValueError("d_model must be divisible by num_heads.")

        if positional_encoding not in {"learned", "sinusoidal"}:
            raise ValueError(
                "positional_encoding must be 'learned' or 'sinusoidal'."
            )

        if positional_encoding == "sinusoidal" and d_model % 2 != 0:
            raise ValueError(
                "Sinusoidal positional encoding requires an even d_model."
            )

        if not isinstance(dropout, (int, float)) or isinstance(dropout, bool):
            raise TypeError("dropout must be numeric.")

        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in the range [0, 1).")

        self.in_channels = in_channels
        self.patch_size = patch_size
        self.d_model = d_model
        self.max_tokens = max_tokens
        self.positional_encoding = positional_encoding

        # Each non-overlapping temporal patch becomes one token.
        self.patch_embedding = nn.Conv1d(
            in_channels=in_channels,
            out_channels=d_model,
            kernel_size=patch_size,
            stride=patch_size,
            padding=0,
        )

        if positional_encoding == "learned":
            self.position_embedding = nn.Parameter(
                torch.empty(1, max_tokens, d_model)
            )
            nn.init.normal_(self.position_embedding, mean=0.0, std=0.02)
            self.register_buffer("sinusoidal_encoding", None)
        else:
            self.register_parameter("position_embedding", None)

            positions = torch.arange(max_tokens, dtype=torch.float32).unsqueeze(1)

            dimensions = torch.arange(
                0, d_model, 2, dtype=torch.float32
            )

            frequencies = torch.exp(
                -math.log(10000.0) * dimensions / d_model
            )

            angles = positions * frequencies.unsqueeze(0)

            encoding = torch.zeros(max_tokens, d_model)
            encoding[:, 0::2] = torch.sin(angles)
            encoding[:, 1::2] = torch.cos(angles)

            self.register_buffer(
                "sinusoidal_encoding",
                encoding.unsqueeze(0),
            )

        self.embedding_dropout = nn.Dropout(dropout)

        self.encoder_layers = nn.ModuleList(
            [
                TransformerEncoderLayer(
                    d_model=d_model,
                    num_heads=num_heads,
                    feedforward_dim=feedforward_dim,
                    dropout=dropout,
                )
                for _ in range(num_encoder_layers)
            ]
        )

        self.final_norm = nn.LayerNorm(d_model)

        self.classifier = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(
        self,
        x: torch.Tensor,
        return_attention: bool = False,
    ):
        """Generate seizure logits and optionally return attention maps."""

        if not isinstance(x, torch.Tensor):
            raise TypeError("Input must be a torch.Tensor.")

        if x.ndim != 3:
            raise ValueError(
                "Expected input shape [batch, channels, samples]."
            )

        if x.shape[0] == 0 or x.shape[2] == 0:
            raise ValueError("Batch size and sample count must be positive.")

        if x.shape[1] != self.in_channels:
            raise ValueError(
                f"Expected {self.in_channels} channels, received {x.shape[1]}."
            )

        if not x.is_floating_point():
            raise TypeError("Input must have a floating-point dtype.")

        if not torch.isfinite(x).all():
            raise ValueError("Input contains NaN or infinite values.")

        if x.shape[2] % self.patch_size != 0:
            raise ValueError(
                "Sample count must be divisible by patch_size."
            )

        token_count = x.shape[2] // self.patch_size

        if token_count != self.max_tokens:
            raise ValueError(
                f"Expected {self.max_tokens} tokens, received {token_count}."
            )

        # [B, C, T] -> [B, D, L] -> [B, L, D]
        x = self.patch_embedding(x)
        x = x.transpose(1, 2)

        if self.positional_encoding == "learned":
            position = self.position_embedding[:, :token_count, :]
        else:
            position = self.sinusoidal_encoding[:, :token_count, :]

        x = self.embedding_dropout(x + position)

        attention_maps = []

        for layer in self.encoder_layers:
            if return_attention:
                x, weights = layer(x, return_attention=True)
                attention_maps.append(weights)
            else:
                x = layer(x)

        x = self.final_norm(x)

        # Mean pooling across temporal tokens.
        x = x.mean(dim=1)

        logits = self.classifier(x).squeeze(-1)

        if return_attention:
            return logits, attention_maps

        return logits
