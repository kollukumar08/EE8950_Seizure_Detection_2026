"""Neural network architectures for EEG seizure detection."""

from src.models.attention import MultiHeadSelfAttention
from src.models.cnn import CNNClassifier
from src.models.transformer import (
    EEGTransformerClassifier,
    TransformerEncoderLayer,
)

__all__ = [
    "CNNClassifier",
    "MultiHeadSelfAttention",
    "TransformerEncoderLayer",
    "EEGTransformerClassifier",
]
