"""Core Transformer building blocks implemented from scratch in PyTorch.

Deliberately avoids torch.nn.Transformer / nn.TransformerEncoder /
nn.TransformerDecoder / nn.MultiheadAttention to keep the architecture
transparent and rubric-aligned.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding added to token embeddings."""

    def __init__(self, d_model: int, max_len: int = 128, dropout: float = 0.1) -> None:
        super().__init__()
        self.dropout = nn.Dropout(dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float) * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))  # [1, max_len, d_model]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq_len = x.size(1)
        return self.dropout(x + self.pe[:, :seq_len, :])


class MultiHeadAttention(nn.Module):
    """Scaled dot-product multi-head attention (self, cross, causal, padding)."""

    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.1) -> None:
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by num_heads ({num_heads})")

        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.attn_dropout = nn.Dropout(dropout)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
        key_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute attention.

        Args:
            query: [B, T_q, D]
            key:   [B, T_k, D]
            value: [B, T_k, D]
            attn_mask: optional boolean mask [T_q, T_k] or [B, 1, T_q, T_k] where True = BLOCKED.
            key_padding_mask: optional boolean mask [B, T_k] where True = PAD (BLOCKED).
        """
        batch_size, t_q, _ = query.size()
        t_k = key.size(1)

        q = self.q_proj(query).view(batch_size, t_q, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(key).view(batch_size, t_k, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(value).view(batch_size, t_k, self.num_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)

        if attn_mask is not None:
            mask = attn_mask
            if mask.dim() == 2:
                mask = mask.unsqueeze(0).unsqueeze(0)  # [1, 1, T_q, T_k]
            scores = scores.masked_fill(mask.bool(), float("-inf"))

        if key_padding_mask is not None:
            pad_mask = key_padding_mask.bool().unsqueeze(1).unsqueeze(2)  # [B, 1, 1, T_k]
            scores = scores.masked_fill(pad_mask, float("-inf"))

        # Guard rows where all positions might be masked (avoid NaN softmax)
        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = torch.nan_to_num(attn_weights, nan=0.0)
        attn_weights = self.attn_dropout(attn_weights)

        out = torch.matmul(attn_weights, v)
        out = out.transpose(1, 2).contiguous().view(batch_size, t_q, self.d_model)
        return self.out_proj(out)


class FeedForward(nn.Module):
    """Position-wise feed-forward network with GELU activation."""

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class EncoderBlock(nn.Module):
    """Pre-LN Transformer Encoder block (self-attention + FFN with residuals)."""

    def __init__(self, d_model: int, num_heads: int, d_ff: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.self_attn = MultiHeadAttention(d_model, num_heads, dropout=dropout)
        self.dropout1 = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = FeedForward(d_model, d_ff, dropout=dropout)

    def forward(self, x: torch.Tensor, key_padding_mask: torch.Tensor | None = None) -> torch.Tensor:
        normed = self.norm1(x)
        x = x + self.dropout1(self.self_attn(normed, normed, normed, key_padding_mask=key_padding_mask))
        x = x + self.ffn(self.norm2(x))
        return x


class DecoderBlock(nn.Module):
    """Pre-LN Transformer Decoder block (causal self-attn + optional cross-attn + FFN)."""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_ff: int,
        dropout: float = 0.1,
        has_cross_attention: bool = False,
    ) -> None:
        super().__init__()
        self.has_cross_attention = has_cross_attention

        self.norm1 = nn.LayerNorm(d_model)
        self.self_attn = MultiHeadAttention(d_model, num_heads, dropout=dropout)
        self.dropout1 = nn.Dropout(dropout)

        if has_cross_attention:
            self.norm_cross = nn.LayerNorm(d_model)
            self.cross_attn = MultiHeadAttention(d_model, num_heads, dropout=dropout)
            self.dropout_cross = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = FeedForward(d_model, d_ff, dropout=dropout)

    def forward(
        self,
        x: torch.Tensor,
        causal_mask: torch.Tensor | None = None,
        tgt_padding_mask: torch.Tensor | None = None,
        memory: torch.Tensor | None = None,
        memory_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        normed = self.norm1(x)
        x = x + self.dropout1(
            self.self_attn(
                normed,
                normed,
                normed,
                attn_mask=causal_mask,
                key_padding_mask=tgt_padding_mask,
            )
        )
        if self.has_cross_attention and memory is not None:
            normed_c = self.norm_cross(x)
            x = x + self.dropout_cross(
                self.cross_attn(
                    normed_c,
                    memory,
                    memory,
                    key_padding_mask=memory_padding_mask,
                )
            )
        x = x + self.ffn(self.norm2(x))
        return x


def make_causal_mask(seq_len: int, device: torch.device) -> torch.Tensor:
    """Return upper-triangular boolean causal mask [seq_len, seq_len] (True = blocked)."""
    return torch.triu(torch.ones(seq_len, seq_len, dtype=torch.bool, device=device), diagonal=1)
