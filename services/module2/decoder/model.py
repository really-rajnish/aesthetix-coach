"""Module 2 — Decoder-Only Causal Transformer Generator (Issue -> Suggestion)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from services.module2.blocks import DecoderBlock, PositionalEncoding, make_causal_mask


def filter_top_k_top_p(
    logits: torch.Tensor,
    top_k: int | None = None,
    top_p: float | None = None,
) -> torch.Tensor:
    """Filter next-token logits using top-k and/or nucleus (top-p) sampling."""
    filtered = logits.clone()

    if top_k is not None and top_k > 0:
        k = min(top_k, filtered.size(-1))
        threshold = torch.topk(filtered, k=k, dim=-1).values[..., -1, None]
        filtered = filtered.masked_fill(filtered < threshold, float("-inf"))

    if top_p is not None and 0.0 < top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(filtered, descending=True, dim=-1)
        cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
        sorted_mask = cumulative_probs > top_p
        # Always keep at least the single highest-probability token
        sorted_mask[..., 1:] = sorted_mask[..., :-1].clone()
        sorted_mask[..., 0] = False
        indices_to_remove = sorted_mask.scatter(dim=-1, index=sorted_indices, src=sorted_mask)
        filtered = filtered.masked_fill(indices_to_remove, float("-inf"))

    return filtered


class TransformerDecoderGenerator(nn.Module):
    """Causal self-attention Decoder LM for generating actionable design suggestions."""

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
        self.layers = nn.ModuleList(
            [
                DecoderBlock(
                    d_model,
                    num_heads,
                    d_ff,
                    dropout=dropout,
                    has_cross_attention=False,
                )
                for _ in range(num_layers)
            ]
        )
        self.norm = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Return next-token logits [B, T, vocab_size] with causal masking."""
        seq_len = input_ids.size(1)
        causal_mask = make_causal_mask(seq_len, device=input_ids.device)
        pad_mask = input_ids.eq(self.pad_id)

        x = self.pos_encoding(self.token_embed(input_ids))
        for layer in self.layers:
            x = layer(x, causal_mask=causal_mask, tgt_padding_mask=pad_mask)
        x = self.norm(x)
        return self.lm_head(x)

    @torch.no_grad()
    def generate(
        self,
        prompt_ids: torch.Tensor,
        eos_id: int,
        max_new_tokens: int = 36,
        greedy: bool = False,
        temperature: float = 0.7,
        top_k: int | None = None,
        top_p: float | None = None,
    ) -> list[int]:
        """Autoregressively generate token IDs from a 1D or [1, T] prompt."""
        self.eval()
        if prompt_ids.dim() == 1:
            generated = prompt_ids.unsqueeze(0).clone()
        else:
            generated = prompt_ids.clone()

        for _ in range(max_new_tokens):
            context = generated[:, -self.max_len :]
            logits = self.forward(context)[:, -1, :]  # [1, V]
            logits[:, self.pad_id] = float("-inf")

            if greedy or temperature <= 0.0:
                next_token = torch.argmax(logits, dim=-1, keepdim=True)
            else:
                scaled = logits / max(temperature, 1e-5)
                filtered = filter_top_k_top_p(scaled, top_k=top_k, top_p=top_p)
                probs = F.softmax(filtered, dim=-1)
                if torch.isnan(probs).any() or probs.sum() <= 0:
                    next_token = torch.argmax(logits, dim=-1, keepdim=True)
                else:
                    next_token = torch.multinomial(probs, num_samples=1)

            generated = torch.cat([generated, next_token], dim=1)
            if int(next_token.item()) == eos_id:
                break

        prompt_len = prompt_ids.size(-1)
        return generated[0, prompt_len:].tolist()
