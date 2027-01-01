"""Module 2 — Encoder-Decoder Transformer Summarizer (Critique -> Summary)."""

from __future__ import annotations

import torch
import torch.nn as nn

from services.module2.blocks import DecoderBlock, EncoderBlock, PositionalEncoding, make_causal_mask


class TransformerSeq2SeqSummarizer(nn.Module):
    """2-layer Encoder + 2-layer Cross-Attention Decoder for concise summaries."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 128,
        num_heads: int = 4,
        num_layers: int = 2,
        d_ff: int = 256,
        max_len: int = 128,
        dropout: float = 0.1,
        pad_id: int = 0,
    ) -> None:
        super().__init__()
        self.pad_id = pad_id
        self.max_len = max_len
        self.token_embed = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        self.pos_encoding = PositionalEncoding(d_model, max_len=max_len, dropout=dropout)

        self.encoder_layers = nn.ModuleList(
            [EncoderBlock(d_model, num_heads, d_ff, dropout=dropout) for _ in range(num_layers)]
        )
        self.encoder_norm = nn.LayerNorm(d_model)

        self.decoder_layers = nn.ModuleList(
            [
                DecoderBlock(
                    d_model,
                    num_heads,
                    d_ff,
                    dropout=dropout,
                    has_cross_attention=True,
                )
                for _ in range(num_layers)
            ]
        )
        self.decoder_norm = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size)

    def encode(self, src_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        src_pad_mask = src_ids.eq(self.pad_id)
        x = self.pos_encoding(self.token_embed(src_ids))
        for layer in self.encoder_layers:
            x = layer(x, key_padding_mask=src_pad_mask)
        return self.encoder_norm(x), src_pad_mask

    def decode(
        self,
        tgt_ids: torch.Tensor,
        memory: torch.Tensor,
        memory_padding_mask: torch.Tensor,
    ) -> torch.Tensor:
        tgt_len = tgt_ids.size(1)
        causal_mask = make_causal_mask(tgt_len, device=tgt_ids.device)
        tgt_pad_mask = tgt_ids.eq(self.pad_id)

        x = self.pos_encoding(self.token_embed(tgt_ids))
        for layer in self.decoder_layers:
            x = layer(
                x,
                causal_mask=causal_mask,
                tgt_padding_mask=tgt_pad_mask,
                memory=memory,
                memory_padding_mask=memory_padding_mask,
            )
        return self.lm_head(self.decoder_norm(x))

    def forward(self, src_ids: torch.Tensor, tgt_ids: torch.Tensor) -> torch.Tensor:
        """Return decoder vocabulary logits [B, T_tgt, vocab_size]."""
        memory, src_pad_mask = self.encode(src_ids)
        return self.decode(tgt_ids, memory, src_pad_mask)

    @torch.no_grad()
    def generate(
        self,
        src_ids: torch.Tensor,
        bos_id: int,
        eos_id: int,
        max_new_tokens: int = 24,
    ) -> list[int]:
        """Greedy autoregressive decoding from source critique sequence."""
        self.eval()
        if src_ids.dim() == 1:
            src_ids = src_ids.unsqueeze(0)
        memory, src_pad_mask = self.encode(src_ids[:, : self.max_len])

        tgt = torch.tensor([[bos_id]], dtype=torch.long, device=src_ids.device)
        for _ in range(max_new_tokens):
            if tgt.size(1) >= self.max_len:
                break
            logits = self.decode(tgt, memory, src_pad_mask)[:, -1, :]
            logits[:, self.pad_id] = float("-inf")
            next_token = torch.argmax(logits, dim=-1, keepdim=True)
            tgt = torch.cat([tgt, next_token], dim=1)
            if int(next_token.item()) == eos_id:
                break

        return tgt[0, 1:].tolist()
