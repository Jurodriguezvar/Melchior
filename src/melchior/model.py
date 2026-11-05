"""Transformer (encoder) para clasificar secuencias de keypoints."""
import torch
import torch.nn as nn

from .preprocessing import FEATURE_DIM, SEQ_LEN


class GestureTransformer(nn.Module):
    def __init__(self, n_classes: int, in_dim: int = FEATURE_DIM, seq_len: int = SEQ_LEN,
                 d_model: int = 64, n_heads: int = 4, n_layers: int = 2,
                 ff: int = 128, dropout: float = 0.1):
        super().__init__()
        self.embed = nn.Linear(in_dim, d_model)
        self.cls = nn.Parameter(torch.zeros(1, 1, d_model))
        self.pos = nn.Parameter(torch.randn(1, seq_len + 1, d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(d_model, n_heads, ff, dropout, batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, n_layers)
        self.head = nn.Linear(d_model, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (batch, seq_len, in_dim) -> logits (batch, n_classes)."""
        b = x.size(0)
        x = self.embed(x)
        x = torch.cat([self.cls.expand(b, -1, -1), x], dim=1) + self.pos
        x = self.encoder(x)
        return self.head(x[:, 0])
