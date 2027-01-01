"""Deterministic word-level tokenizer for Module 2 custom Transformers."""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Iterable

PAD_TOKEN = "<PAD>"
UNK_TOKEN = "<UNK>"
BOS_TOKEN = "<BOS>"
EOS_TOKEN = "<EOS>"
CLS_TOKEN = "<CLS>"

SPECIAL_TOKENS: dict[str, int] = {
    PAD_TOKEN: 0,
    UNK_TOKEN: 1,
    BOS_TOKEN: 2,
    EOS_TOKEN: 3,
    CLS_TOKEN: 4,
}

_TOKEN_RE = re.compile(r"#[0-9a-fA-F]{3,6}|[a-zA-Z0-9]+(?:[-'][a-zA-Z0-9]+)*|[.,!?;:/%()]+")
_NO_SPACE_BEFORE = {".", ",", "!", "?", ";", ":", ")", "%"}
_NO_SPACE_AFTER = {"("}


def tokenize_text(text: str) -> list[str]:
    """Split text deterministically into lowercase word and punctuation tokens."""
    return _TOKEN_RE.findall(text.lower())


class WordTokenizer:
    """Compact deterministic word-level tokenizer with special token support."""

    def __init__(self, vocab: dict[str, int] | None = None) -> None:
        self.vocab: dict[str, int] = dict(SPECIAL_TOKENS)
        if vocab:
            self.vocab.update(vocab)
        self._rebuild_inv_vocab()

    def _rebuild_inv_vocab(self) -> None:
        self.inv_vocab: dict[int, str] = {idx: tok for tok, idx in self.vocab.items()}

    @property
    def pad_id(self) -> int:
        return SPECIAL_TOKENS[PAD_TOKEN]

    @property
    def unk_id(self) -> int:
        return SPECIAL_TOKENS[UNK_TOKEN]

    @property
    def bos_id(self) -> int:
        return SPECIAL_TOKENS[BOS_TOKEN]

    @property
    def eos_id(self) -> int:
        return SPECIAL_TOKENS[EOS_TOKEN]

    @property
    def cls_id(self) -> int:
        return SPECIAL_TOKENS[CLS_TOKEN]

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    def fit(self, texts: Iterable[str], min_freq: int = 2) -> "WordTokenizer":
        """Build deterministic vocabulary ordered by descending frequency then lex.

        Words appearing fewer than `min_freq` times map to `<UNK>` to prevent
        embedding bloat and improve generalization on unseen designs.
        """
        counts: Counter[str] = Counter()
        for text in texts:
            counts.update(tokenize_text(text))

        self.vocab = dict(SPECIAL_TOKENS)
        sorted_tokens = sorted(
            ((tok, freq) for tok, freq in counts.items() if freq >= min_freq and tok not in SPECIAL_TOKENS),
            key=lambda item: (-item[1], item[0]),
        )
        for tok, _ in sorted_tokens:
            self.vocab[tok] = len(self.vocab)
        self._rebuild_inv_vocab()
        return self

    def encode(
        self,
        text: str,
        max_len: int,
        add_cls: bool = False,
        add_bos_eos: bool = False,
    ) -> list[int]:
        """Encode text into fixed-length token ID list with optional special tokens."""
        tokens = tokenize_text(text)
        ids = [self.vocab.get(tok, self.unk_id) for tok in tokens]

        prefix: list[int] = []
        suffix: list[int] = []
        if add_cls:
            prefix.append(self.cls_id)
        if add_bos_eos:
            prefix.append(self.bos_id)
            suffix.append(self.eos_id)

        content_budget = max(0, max_len - len(prefix) - len(suffix))
        seq = prefix + ids[:content_budget] + suffix
        if len(seq) < max_len:
            seq = seq + [self.pad_id] * (max_len - len(seq))
        else:
            seq = seq[:max_len]
        return seq

    def decode(self, ids: Iterable[int], skip_special: bool = True, stop_at_eos: bool = True) -> str:
        """Convert token IDs back into readable text."""
        special_ids = set(SPECIAL_TOKENS.values())
        pieces: list[str] = []
        for raw_id in ids:
            idx = int(raw_id)
            if stop_at_eos and idx == self.eos_id:
                break
            if skip_special and idx in special_ids:
                continue
            token = self.inv_vocab.get(idx, UNK_TOKEN)
            if not pieces:
                pieces.append(token)
            elif token in _NO_SPACE_BEFORE or pieces[-1] in _NO_SPACE_AFTER:
                pieces.append(token)
            else:
                pieces.append(" " + token)
        return "".join(pieces)

    def save(self, path: str | Path) -> None:
        """Serialize tokenizer vocabulary and special tokens to JSON."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "type": "WordTokenizer",
            "special_tokens": SPECIAL_TOKENS,
            "vocab": self.vocab,
        }
        target.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "WordTokenizer":
        """Load tokenizer vocabulary from JSON."""
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(vocab=payload["vocab"])
