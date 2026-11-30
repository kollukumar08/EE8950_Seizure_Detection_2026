"""Custom multi-head self-attention for EEG Transformer models."""

import torch
import torch.nn as nn


class MultiHeadSelfAttention(nn.Module):
    """Multi-head self-attention implemented without built-in attention APIs.

    Input:
        x: Tensor of shape [batch, sequence_length, d_model]

    Output:
        Tensor of shape [batch, sequence_length, d_model]

    When return_attention=True, also returns attention weights of shape
    [batch, num_heads, sequence_length, sequence_length].
    """

    def __init__(
        self,
        d_model: int = 128,
        num_heads: int = 4,
        dropout: float = 0.1,
        bias: bool = True,
    ) -> None:
        super().__init__()

        if not isinstance(d_model, int) or isinstance(d_model, bool) or d_model <= 0:
            raise ValueError("d_model must be a positive integer.")

        if not isinstance(num_heads, int) or isinstance(num_heads, bool) or num_heads <= 0:
            raise ValueError("num_heads must be a positive integer.")

        if d_model % num_heads != 0:
            raise ValueError("d_model must be divisible by num_heads.")

        if not isinstance(dropout, (int, float)) or isinstance(dropout, bool):
            raise TypeError("dropout must be a numeric value.")

        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in the range [0, 1).")

        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.scale = self.head_dim ** -0.5

        self.qkv_projection = nn.Linear(
            d_model,
            3 * d_model,
            bias=bias,
        )

        self.attention_dropout = nn.Dropout(dropout)

        self.output_projection = nn.Linear(
            d_model,
            d_model,
            bias=bias,
        )


    def forward(
        self,
        x: torch.Tensor,
        return_attention: bool = False,
    ):
        """Apply custom multi-head self-attention."""

        if not isinstance(x, torch.Tensor):
            raise TypeError("Input must be a torch.Tensor.")

        if x.ndim != 3:
            raise ValueError(
                "Expected input shape [batch, sequence_length, d_model]."
            )

        if x.shape[-1] != self.d_model:
            raise ValueError(
                f"Expected embedding dimension {self.d_model}, "
                f"received {x.shape[-1]}."
            )

        if x.shape[0] == 0 or x.shape[1] == 0:
            raise ValueError("Batch size and sequence length must be positive.")

        if not x.is_floating_point():
            raise TypeError("Attention input must have a floating-point dtype.")

        if not torch.isfinite(x).all():
            raise ValueError("Attention input contains NaN or infinite values.")

        batch_size, sequence_length, _ = x.shape

        # Joint query, key and value projection.
        qkv = self.qkv_projection(x)

        # [B, L, 3D] -> [B, L, 3, H, Dh]
        qkv = qkv.reshape(
            batch_size,
            sequence_length,
            3,
            self.num_heads,
            self.head_dim,
        )

        # [B, L, 3, H, Dh] -> [3, B, H, L, Dh]
        qkv = qkv.permute(2, 0, 3, 1, 4).contiguous()

        query, key, value = qkv.unbind(dim=0)

        # Scaled dot-product attention, implemented explicitly.
        scores = torch.matmul(
            query,
            key.transpose(-2, -1),
        ) * self.scale

        attention_weights = torch.softmax(scores, dim=-1)

        # Preserve pre-dropout attention weights for analysis.
        context_weights = self.attention_dropout(attention_weights)

        context = torch.matmul(context_weights, value)

        # [B, H, L, Dh] -> [B, L, D]
        context = (
            context.transpose(1, 2)
            .contiguous()
            .reshape(batch_size, sequence_length, self.d_model)
        )

        output = self.output_projection(context)

        if return_attention:
            return output, attention_weights

        return output
