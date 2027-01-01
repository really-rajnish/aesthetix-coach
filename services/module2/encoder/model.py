"""Module 2 — Encoder-Only Transformer Classifier (masked mean pooling, v2)."""

from __future__ import annotations

import torch
import torch.nn as nn

from services.module2.blocks import EncoderBlock, PositionalEncoding


class TransformerEncoderClassifier(nn.Module):
    """Token + positional embeddings -> N EncoderBlocks -> masked mean pool -> Linear."""

    def __init__(
        self,
        vocab_size: int,
        num_classes: int = 7,
        d_model: int = 128,
        num_heads: int = 4,
        num_layers: int = 2,
        d_ff: int = 256,
        max_len: int = 128,
        dropout: float = 0.25,
        pad_id: int = 0,
    ) -> None:
        super().__init__()
        self.pad_id = pad_id
        self.max_len = max_len
        self.token_embed = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        self.pos_encoding = PositionalEncoding(d_model, max_len=max_len, dropout=dropout)
        self.layers = nn.ModuleList(
            [EncoderBlock(d_model, num_heads, d_ff, dropout=dropout) for _ in range(num_layers)]
        )
        self.norm = nn.LayerNorm(d_model)
        self.classifier_dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(d_model, num_classes)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Return classification logits [B, num_classes] using masked mean pooling."""
        key_padding_mask = input_ids.eq(self.pad_id)
        x = self.pos_encoding(self.token_embed(input_ids))
        for layer in self.layers:
            x = layer(x, key_padding_mask=key_padding_mask)
        x = self.norm(x)

        # Masked mean pooling across all non-<PAD> token positions
        valid_mask = (~key_padding_mask).unsqueeze(-1).to(x.dtype)  # [B, T, 1]
        summed = (x * valid_mask).sum(dim=1)
        counts = valid_mask.sum(dim=1).clamp(min=1.0)
        pooled = summed / counts
        return self.classifier(self.classifier_dropout(pooled))
