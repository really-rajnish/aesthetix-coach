"""Automated tests for Module 2 dataset, tokenizer, transformers, and FastAPI."""

from __future__ import annotations

import csv
from pathlib import Path

import torch
from fastapi.testclient import TestClient

from services.module2.data.build_dataset import REQUIRED_CLASSES
from services.module2.data.tokenizer import SPECIAL_TOKENS, WordTokenizer
from services.module2.decoder.model import TransformerDecoderGenerator
from services.module2.encoder.model import TransformerEncoderClassifier
from services.module2.main import app
from services.module2.seq2seq.model import TransformerSeq2SeqSummarizer

DATA_DIR = Path("data/processed")
client = TestClient(app)


def _read_groups(path: Path) -> set[str]:
    with path.open("r", encoding="utf-8") as fh:
        return {row["split_group"] for row in csv.DictReader(fh)}


def _read_labels(path: Path) -> set[str]:
    with path.open("r", encoding="utf-8") as fh:
        return {row["issue_label"] for row in csv.DictReader(fh)}


def _read_inputs(path: Path) -> set[str]:
    with path.open("r", encoding="utf-8") as fh:
        return {row["input_text"] for row in csv.DictReader(fh)}


def test_leakage_safe_dataset_splits_have_zero_group_overlap() -> None:
    """Train, val, and test splits share zero split_group IDs or exact input_text."""
    train_groups = _read_groups(DATA_DIR / "train.csv")
    val_groups = _read_groups(DATA_DIR / "val.csv")
    test_groups = _read_groups(DATA_DIR / "test.csv")

    assert train_groups and val_groups and test_groups
    assert train_groups.isdisjoint(val_groups)
    assert train_groups.isdisjoint(test_groups)
    assert val_groups.isdisjoint(test_groups)

    train_inputs = _read_inputs(DATA_DIR / "train.csv")
    val_inputs = _read_inputs(DATA_DIR / "val.csv")
    test_inputs = _read_inputs(DATA_DIR / "test.csv")
    assert train_inputs.isdisjoint(test_inputs)
    assert train_inputs.isdisjoint(val_inputs)
    assert val_inputs.isdisjoint(test_inputs)

    expected = set(REQUIRED_CLASSES)
    assert _read_labels(DATA_DIR / "train.csv") == expected
    assert _read_labels(DATA_DIR / "val.csv") == expected
    assert _read_labels(DATA_DIR / "test.csv") == expected


def test_tokenizer_round_trip_and_special_tokens(tmp_path: Path) -> None:
    """WordTokenizer preserves special IDs, round-trips text, and filters rare tokens."""
    tok = WordTokenizer().fit(
        ["Use strong contrast (#334155) for body copy, please!", "Align cards on a 12-column grid."],
        min_freq=1,
    )
    assert tok.pad_id == SPECIAL_TOKENS["<PAD>"] == 0
    assert tok.unk_id == SPECIAL_TOKENS["<UNK>"] == 1
    assert tok.bos_id == SPECIAL_TOKENS["<BOS>"] == 2
    assert tok.eos_id == SPECIAL_TOKENS["<EOS>"] == 3
    assert tok.cls_id == SPECIAL_TOKENS["<CLS>"] == 4

    encoded_cls = tok.encode("Align cards on a 12-column grid.", max_len=16, add_cls=True)
    assert len(encoded_cls) == 16
    assert encoded_cls[0] == tok.cls_id
    assert encoded_cls[-1] == tok.pad_id

    encoded_seq = tok.encode("Use strong contrast (#334155) for body copy.", max_len=20, add_bos_eos=True)
    assert encoded_seq[0] == tok.bos_id
    assert tok.eos_id in encoded_seq

    decoded = tok.decode(encoded_seq)
    assert "strong contrast" in decoded
    assert "#334155" in decoded

    # Verify default min_freq=2 maps singleton words to <UNK>
    tok_freq2 = WordTokenizer().fit(["grid grid rareword"])
    assert "grid" in tok_freq2.vocab
    assert "rareword" not in tok_freq2.vocab
    assert tok_freq2.encode("rareword", max_len=3)[0] == tok_freq2.unk_id

    save_path = tmp_path / "tok.json"
    tok.save(save_path)
    reloaded = WordTokenizer.load(save_path)
    assert reloaded.vocab == tok.vocab
    assert reloaded.decode(encoded_seq) == decoded


def test_transformer_forward_shapes_and_causal_masking() -> None:
    """Verify output shapes for all 3 models and strict causal masking in Decoder."""
    vocab_size = 64
    batch, src_len, tgt_len = 2, 12, 8

    # Encoder
    enc = TransformerEncoderClassifier(vocab_size=vocab_size, num_classes=7, max_len=32)
    enc_ids = torch.randint(1, vocab_size, (batch, src_len))
    enc_ids[:, 0] = 4  # <CLS>
    enc_logits = enc(enc_ids)
    assert enc_logits.shape == (batch, 7)

    # Decoder shapes + strict causal invariance test
    dec = TransformerDecoderGenerator(vocab_size=vocab_size, max_len=32)
    dec.eval()
    dec_ids_a = torch.randint(1, vocab_size, (1, src_len))
    dec_ids_b = dec_ids_a.clone()
    # Mutate future tokens starting at index 5
    dec_ids_b[0, 5:] = (dec_ids_b[0, 5:] + 7) % (vocab_size - 1) + 1

    with torch.no_grad():
        logits_a = dec(dec_ids_a)
        logits_b = dec(dec_ids_b)

    assert logits_a.shape == (1, src_len, vocab_size)
    # Positions 0..4 MUST be strictly identical despite changing tokens 5..end
    assert torch.allclose(logits_a[:, :5, :], logits_b[:, :5, :], atol=1e-5)

    # Seq2Seq
    s2s = TransformerSeq2SeqSummarizer(vocab_size=vocab_size, max_len=32)
    src_ids = torch.randint(1, vocab_size, (batch, src_len))
    tgt_ids = torch.randint(1, vocab_size, (batch, tgt_len))
    s2s_logits = s2s(src_ids, tgt_ids)
    assert s2s_logits.shape == (batch, tgt_len, vocab_size)


def test_module2_endpoints_return_200_and_422_error_envelope() -> None:
    """FastAPI endpoints return valid 200 payloads and 422 INVALID_INPUT envelopes."""
    # Health
    h = client.get("/health")
    assert h.status_code == 200
    assert h.json()["status"] == "healthy"
    assert h.json()["service"] == "module2"
    assert all(h.json()["models_available"].values())

    # Classify
    c = client.post("/m2/classify", json={"text": "Light gray body text looks faded on white background."})
    assert c.status_code == 200
    c_body = c.json()
    assert c_body["issue_label"] in REQUIRED_CLASSES
    assert 0.0 <= c_body["confidence"] <= 1.0
    assert set(c_body["class_probabilities"].keys()) == set(REQUIRED_CLASSES)

    # Generate
    g = client.post(
        "/m2/generate",
        json={"issue_text": "Buttons sit tightly against paragraph copy.", "temperature": 0.7, "top_k": 20, "top_p": 0.9},
    )
    assert g.status_code == 200
    assert isinstance(g.json()["suggestion"], str) and len(g.json()["suggestion"]) > 0

    # Summarize
    s = client.post(
        "/m2/summarize",
        json={
            "critique_text": (
                "Card titles press directly against rounded card edges without internal padding. "
                "Add 20px to 24px of uniform internal padding so titles and text sit comfortably."
            )
        },
    )
    assert s.status_code == 200
    assert isinstance(s.json()["summary"], str) and len(s.json()["summary"]) > 0

    # Invalid payloads -> 422 INVALID_INPUT
    for path, bad_payload in (
        ("/m2/classify", {"text": "hi"}),
        ("/m2/generate", {"issue_text": "no", "extra": 123}),
        ("/m2/summarize", {"critique_text": "short"}),
    ):
        resp = client.post(path, json=bad_payload)
        assert resp.status_code == 422
        body = resp.json()
        assert body["success"] is False
        assert body["error"]["code"] == "INVALID_INPUT"
        assert body["request_id"] == resp.headers.get("X-Request-ID")
