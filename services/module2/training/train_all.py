"""Sequential CPU-only training & evaluation pipeline for all 3 Module 2 models.

Trains:
  1. Encoder-Only Classifier  -> models/encoder_classifier.pt
  2. Decoder-Only Generator   -> models/decoder_generator.pt
  3. Seq2Seq Summarizer       -> models/seq2seq_summarizer.pt

Fits the tokenizer strictly on train.csv (zero vocab leakage) and writes all
real metrics, epoch curves, hyperparameters, and samples to:
  data/evaluation/module2_results.json
"""

from __future__ import annotations

import csv
import gc
import json
import math
import random
import time
from pathlib import Path

import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from torch.utils.data import DataLoader, TensorDataset

from services.module2.data.build_dataset import REQUIRED_CLASSES
from services.module2.data.tokenizer import WordTokenizer, tokenize_text
from services.module2.decoder.model import TransformerDecoderGenerator
from services.module2.encoder.model import TransformerEncoderClassifier
from services.module2.seq2seq.model import TransformerSeq2SeqSummarizer

# Compact CPU-friendly hyperparameters (v2 optimized — 8 GB RAM / Intel iGPU)
SEED = 42
NUM_LAYERS = 2
NUM_HEADS = 4
D_MODEL = 128
D_FF = 256
MAX_LEN = 128
TGT_MAX_LEN = 48
BATCH_SIZE = 16
LR = 1e-3
WEIGHT_DECAY = 1e-2
MAX_EPOCHS = 18
PATIENCE = 4
ENCODER_DROPOUT = 0.25
SEQ_DROPOUT = 0.15
LABEL_SMOOTHING = 0.05
MIN_FREQ = 2

DATA_DIR = Path("data/processed")
MODELS_DIR = Path("models")
EVAL_PATH = Path("data/evaluation/module2_results.json")
BASELINE_PATH = Path("data/evaluation/module2_baseline_v1.json")

LABEL_TO_ID = {label: idx for idx, label in enumerate(REQUIRED_CLASSES)}
ID_TO_LABEL = {idx: label for label, idx in LABEL_TO_ID.items()}


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    torch.manual_seed(seed)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def load_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _lcs_length(a: list[str], b: list[str]) -> int:
    """Pure-Python Longest Common Subsequence length for ROUGE-L."""
    if not a or not b:
        return 0
    prev = [0] * (len(b) + 1)
    for tok_a in a:
        curr = [0] * (len(b) + 1)
        for j, tok_b in enumerate(b, start=1):
            if tok_a == tok_b:
                curr[j] = prev[j - 1] + 1
            else:
                curr[j] = prev[j] if prev[j] >= curr[j - 1] else curr[j - 1]
        prev = curr
    return prev[-1]


def rouge_l_scores(prediction: str, reference: str) -> tuple[float, float, float]:
    """Return (precision, recall, f1) ROUGE-L scores using word tokens."""
    pred_toks = tokenize_text(prediction)
    ref_toks = tokenize_text(reference)
    if not pred_toks or not ref_toks:
        return 0.0, 0.0, 0.0
    lcs = _lcs_length(pred_toks, ref_toks)
    precision = lcs / len(pred_toks)
    recall = lcs / len(ref_toks)
    if precision + recall == 0:
        return 0.0, 0.0, 0.0
    f1 = 2 * precision * recall / (precision + recall)
    return precision, recall, f1


def build_decoder_example(
    row: dict[str, str],
    tokenizer: WordTokenizer,
    max_len: int = MAX_LEN,
) -> tuple[list[int], list[int]]:
    """Build shifted causal LM input/label IDs masking prompt tokens to -100."""
    prefix_text = f"issue: {row['input_text']} suggestion:"
    prefix_ids = [tokenizer.bos_id] + [
        tokenizer.vocab.get(tok, tokenizer.unk_id) for tok in tokenize_text(prefix_text)
    ]
    target_ids = [
        tokenizer.vocab.get(tok, tokenizer.unk_id) for tok in tokenize_text(row["suggestion"])
    ] + [tokenizer.eos_id]

    full_ids = (prefix_ids + target_ids)[:max_len]
    prompt_len = min(len(prefix_ids), len(full_ids))

    # Next-token shift: input = full[:-1], target = full[1:]
    inp = full_ids[:-1]
    lbl = full_ids[1:]

    # Mask prompt positions so LM loss focuses on generating the suggestion
    mask_until = max(0, prompt_len - 1)
    for i in range(min(mask_until, len(lbl))):
        lbl[i] = -100

    seq_len = max_len - 1
    if len(inp) < seq_len:
        pad_n = seq_len - len(inp)
        inp = inp + [tokenizer.pad_id] * pad_n
        lbl = lbl + [-100] * pad_n
    return inp, lbl


def train_encoder(
    train_rows: list[dict[str, str]],
    val_rows: list[dict[str, str]],
    test_rows: list[dict[str, str]],
    tokenizer: WordTokenizer,
    device: torch.device,
) -> dict:
    """Train & evaluate the Encoder-Only 7-class design issue classifier."""
    print("\n=== Training Model 1/3: Encoder-Only Classifier ===")
    set_seed(SEED)
    t0 = time.perf_counter()

    def make_loader(rows: list[dict[str, str]], shuffle: bool) -> DataLoader:
        x = torch.tensor(
            [tokenizer.encode(r["input_text"], MAX_LEN, add_cls=True) for r in rows],
            dtype=torch.long,
        )
        y = torch.tensor([LABEL_TO_ID[r["issue_label"]] for r in rows], dtype=torch.long)
        return DataLoader(TensorDataset(x, y), batch_size=BATCH_SIZE, shuffle=shuffle)

    train_loader = make_loader(train_rows, shuffle=True)
    val_loader = make_loader(val_rows, shuffle=False)
    test_loader = make_loader(test_rows, shuffle=False)

    model = TransformerEncoderClassifier(
        vocab_size=tokenizer.vocab_size,
        num_classes=len(REQUIRED_CLASSES),
        d_model=D_MODEL,
        num_heads=NUM_HEADS,
        num_layers=NUM_LAYERS,
        d_ff=D_FF,
        max_len=MAX_LEN,
        dropout=ENCODER_DROPOUT,
        pad_id=tokenizer.pad_id,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)
    criterion = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING)

    best_val_loss = float("inf")
    best_epoch = 0
    best_state = None
    no_improve = 0
    history: list[dict] = []

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        train_loss_sum = 0.0
        train_n = 0
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            logits = model(bx)
            loss = criterion(logits, by)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_loss_sum += loss.item() * bx.size(0)
            train_n += bx.size(0)

        model.eval()
        val_loss_sum = 0.0
        val_n = 0
        val_preds: list[int] = []
        val_true: list[int] = []
        with torch.no_grad():
            for bx, by in val_loader:
                bx, by = bx.to(device), by.to(device)
                logits = model(bx)
                loss = criterion(logits, by)
                val_loss_sum += loss.item() * bx.size(0)
                val_n += bx.size(0)
                val_preds.extend(torch.argmax(logits, dim=-1).tolist())
                val_true.extend(by.tolist())

        tr_loss = train_loss_sum / train_n
        vl_loss = val_loss_sum / val_n
        vl_acc = accuracy_score(val_true, val_preds)
        history.append(
            {
                "epoch": epoch,
                "train_loss": round(tr_loss, 4),
                "val_loss": round(vl_loss, 4),
                "val_accuracy": round(float(vl_acc), 4),
            }
        )
        scheduler.step(vl_loss)
        print(
            f"  Epoch {epoch:02d}/{MAX_EPOCHS} | train_loss={tr_loss:.4f} | "
            f"val_loss={vl_loss:.4f} | val_acc={vl_acc:.4f} | lr={optimizer.param_groups[0]['lr']:.2e}",
            flush=True,
        )

        if vl_loss < best_val_loss - 1e-4:
            best_val_loss = vl_loss
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= PATIENCE:
                print(f"  Early stopping at epoch {epoch} (best epoch {best_epoch})")
                break

    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()

    test_preds: list[int] = []
    test_true: list[int] = []
    with torch.no_grad():
        for bx, by in test_loader:
            bx = bx.to(device)
            logits = model(bx)
            test_preds.extend(torch.argmax(logits, dim=-1).tolist())
            test_true.extend(by.tolist())

    acc = float(accuracy_score(test_true, test_preds))
    macro_f1 = float(f1_score(test_true, test_preds, average="macro"))
    cm = confusion_matrix(test_true, test_preds, labels=list(range(len(REQUIRED_CLASSES)))).tolist()

    ckpt_path = MODELS_DIR / "encoder_classifier.pt"
    torch.save(
        {
            "state_dict": best_state,
            "config": {
                "vocab_size": tokenizer.vocab_size,
                "num_classes": len(REQUIRED_CLASSES),
                "d_model": D_MODEL,
                "num_heads": NUM_HEADS,
                "num_layers": NUM_LAYERS,
                "d_ff": D_FF,
                "max_len": MAX_LEN,
                "dropout": ENCODER_DROPOUT,
                "pad_id": tokenizer.pad_id,
                "classes": list(REQUIRED_CLASSES),
            },
        },
        ckpt_path,
    )
    elapsed = round(time.perf_counter() - t0, 2)
    print(f"  Saved {ckpt_path} | Test Accuracy={acc:.4f} | Macro-F1={macro_f1:.4f} | time={elapsed}s")

    return {
        "checkpoint": str(ckpt_path).replace("\\", "/"),
        "parameters": count_parameters(model),
        "best_epoch": best_epoch,
        "best_val_loss": round(best_val_loss, 4),
        "train_time_seconds": elapsed,
        "test_accuracy": round(acc, 4),
        "test_macro_f1": round(macro_f1, 4),
        "classes": list(REQUIRED_CLASSES),
        "confusion_matrix": cm,
        "history": history,
    }


def train_decoder(
    train_rows: list[dict[str, str]],
    val_rows: list[dict[str, str]],
    test_rows: list[dict[str, str]],
    tokenizer: WordTokenizer,
    device: torch.device,
) -> dict:
    """Train & evaluate the Decoder-Only causal suggestion generator."""
    print("\n=== Training Model 2/3: Decoder-Only Suggestion Generator ===")
    set_seed(SEED)
    t0 = time.perf_counter()

    def make_loader(rows: list[dict[str, str]], shuffle: bool) -> DataLoader:
        pairs = [build_decoder_example(r, tokenizer, MAX_LEN) for r in rows]
        x = torch.tensor([p[0] for p in pairs], dtype=torch.long)
        y = torch.tensor([p[1] for p in pairs], dtype=torch.long)
        return DataLoader(TensorDataset(x, y), batch_size=BATCH_SIZE, shuffle=shuffle)

    train_loader = make_loader(train_rows, shuffle=True)
    val_loader = make_loader(val_rows, shuffle=False)

    model = TransformerDecoderGenerator(
        vocab_size=tokenizer.vocab_size,
        d_model=D_MODEL,
        num_heads=NUM_HEADS,
        num_layers=NUM_LAYERS,
        d_ff=D_FF,
        max_len=MAX_LEN,
        dropout=SEQ_DROPOUT,
        pad_id=tokenizer.pad_id,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)
    criterion = nn.CrossEntropyLoss(ignore_index=-100)

    best_val_loss = float("inf")
    best_epoch = 0
    best_state = None
    no_improve = 0
    history: list[dict] = []

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        train_loss_sum = 0.0
        train_n = 0
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            logits = model(bx)
            loss = criterion(logits.view(-1, logits.size(-1)), by.view(-1))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_loss_sum += loss.item() * bx.size(0)
            train_n += bx.size(0)

        model.eval()
        val_loss_sum = 0.0
        val_n = 0
        with torch.no_grad():
            for bx, by in val_loader:
                bx, by = bx.to(device), by.to(device)
                logits = model(bx)
                loss = criterion(logits.view(-1, logits.size(-1)), by.view(-1))
                val_loss_sum += loss.item() * bx.size(0)
                val_n += bx.size(0)

        tr_loss = train_loss_sum / train_n
        vl_loss = val_loss_sum / val_n
        vl_ppl = math.exp(min(vl_loss, 20.0))
        history.append(
            {
                "epoch": epoch,
                "train_loss": round(tr_loss, 4),
                "val_loss": round(vl_loss, 4),
                "val_perplexity": round(vl_ppl, 2),
            }
        )
        scheduler.step(vl_loss)
        print(
            f"  Epoch {epoch:02d}/{MAX_EPOCHS} | train_loss={tr_loss:.4f} | "
            f"val_loss={vl_loss:.4f} | val_ppl={vl_ppl:.2f} | lr={optimizer.param_groups[0]['lr']:.2e}",
            flush=True,
        )

        if vl_loss < best_val_loss - 1e-4:
            best_val_loss = vl_loss
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= PATIENCE:
                print(f"  Early stopping at epoch {epoch} (best epoch {best_epoch})")
                break

    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()

    # Sampling comparison on 3 distinct test issues across temperature, top-k, top-p
    seen_labels: set[str] = set()
    sample_issues: list[dict[str, str]] = []
    for row in test_rows:
        if row["issue_label"] not in seen_labels:
            seen_labels.add(row["issue_label"])
            sample_issues.append(row)
        if len(sample_issues) == 3:
            break

    sampling_configs = [
        {"name": "greedy", "greedy": True, "temperature": 0.0, "top_k": None, "top_p": None},
        {"name": "temp_0.2", "greedy": False, "temperature": 0.2, "top_k": None, "top_p": None},
        {"name": "temp_0.7", "greedy": False, "temperature": 0.7, "top_k": None, "top_p": None},
        {"name": "temp_1.0", "greedy": False, "temperature": 1.0, "top_k": None, "top_p": None},
        {"name": "top_k_5", "greedy": False, "temperature": 0.7, "top_k": 5, "top_p": None},
        {"name": "top_k_20", "greedy": False, "temperature": 0.7, "top_k": 20, "top_p": None},
        {"name": "top_k_50", "greedy": False, "temperature": 0.7, "top_k": 50, "top_p": None},
        {"name": "top_p_0.8", "greedy": False, "temperature": 0.7, "top_k": None, "top_p": 0.8},
        {"name": "top_p_0.9", "greedy": False, "temperature": 0.7, "top_k": None, "top_p": 0.9},
        {"name": "top_p_0.95", "greedy": False, "temperature": 0.7, "top_k": None, "top_p": 0.95},
    ]

    sampling_comparison: list[dict] = []
    for row in sample_issues:
        prompt_str = f"issue: {row['input_text']} suggestion:"
        prompt_ids = [tokenizer.bos_id] + [
            tokenizer.vocab.get(tok, tokenizer.unk_id) for tok in tokenize_text(prompt_str)
        ]
        prompt_tensor = torch.tensor(prompt_ids, dtype=torch.long, device=device)

        outputs: dict[str, str] = {}
        for cfg in sampling_configs:
            torch.manual_seed(SEED)
            gen_ids = model.generate(
                prompt_tensor,
                eos_id=tokenizer.eos_id,
                max_new_tokens=30,
                greedy=cfg["greedy"],
                temperature=cfg["temperature"],
                top_k=cfg["top_k"],
                top_p=cfg["top_p"],
            )
            outputs[cfg["name"]] = tokenizer.decode(gen_ids)

        sampling_comparison.append(
            {
                "issue_label": row["issue_label"],
                "input_text": row["input_text"],
                "reference_suggestion": row["suggestion"],
                "outputs": outputs,
            }
        )

    ckpt_path = MODELS_DIR / "decoder_generator.pt"
    torch.save(
        {
            "state_dict": best_state,
            "config": {
                "vocab_size": tokenizer.vocab_size,
                "d_model": D_MODEL,
                "num_heads": NUM_HEADS,
                "num_layers": NUM_LAYERS,
                "d_ff": D_FF,
                "max_len": MAX_LEN,
                "dropout": SEQ_DROPOUT,
                "pad_id": tokenizer.pad_id,
            },
        },
        ckpt_path,
    )
    elapsed = round(time.perf_counter() - t0, 2)
    best_ppl = round(math.exp(min(best_val_loss, 20.0)), 2)
    print(f"  Saved {ckpt_path} | Best val_loss={best_val_loss:.4f} | val_ppl={best_ppl} | time={elapsed}s")

    return {
        "checkpoint": str(ckpt_path).replace("\\", "/"),
        "parameters": count_parameters(model),
        "best_epoch": best_epoch,
        "best_val_loss": round(best_val_loss, 4),
        "best_val_perplexity": best_ppl,
        "train_time_seconds": elapsed,
        "history": history,
        "sampling_comparison": sampling_comparison,
    }


def train_seq2seq(
    train_rows: list[dict[str, str]],
    val_rows: list[dict[str, str]],
    test_rows: list[dict[str, str]],
    tokenizer: WordTokenizer,
    device: torch.device,
) -> dict:
    """Train & evaluate the Encoder-Decoder critique summarizer with ROUGE-L."""
    print("\n=== Training Model 3/3: Seq2Seq Critique Summarizer ===")
    set_seed(SEED)
    t0 = time.perf_counter()

    def make_loader(rows: list[dict[str, str]], shuffle: bool) -> DataLoader:
        src = torch.tensor(
            [
                tokenizer.encode(f"{r['input_text']} {r['suggestion']}", MAX_LEN)
                for r in rows
            ],
            dtype=torch.long,
        )
        tgt = torch.tensor(
            [
                tokenizer.encode(r["critique_summary"], TGT_MAX_LEN, add_bos_eos=True)
                for r in rows
            ],
            dtype=torch.long,
        )
        return DataLoader(TensorDataset(src, tgt), batch_size=BATCH_SIZE, shuffle=shuffle)

    train_loader = make_loader(train_rows, shuffle=True)
    val_loader = make_loader(val_rows, shuffle=False)

    model = TransformerSeq2SeqSummarizer(
        vocab_size=tokenizer.vocab_size,
        d_model=D_MODEL,
        num_heads=NUM_HEADS,
        num_layers=NUM_LAYERS,
        d_ff=D_FF,
        max_len=MAX_LEN,
        dropout=SEQ_DROPOUT,
        pad_id=tokenizer.pad_id,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)
    criterion = nn.CrossEntropyLoss(ignore_index=tokenizer.pad_id)

    best_val_loss = float("inf")
    best_epoch = 0
    best_state = None
    no_improve = 0
    history: list[dict] = []

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        train_loss_sum = 0.0
        train_n = 0
        for bsrc, btgt in train_loader:
            bsrc, btgt = bsrc.to(device), btgt.to(device)
            tgt_in = btgt[:, :-1]
            tgt_out = btgt[:, 1:]
            optimizer.zero_grad()
            logits = model(bsrc, tgt_in)
            loss = criterion(logits.reshape(-1, logits.size(-1)), tgt_out.reshape(-1))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_loss_sum += loss.item() * bsrc.size(0)
            train_n += bsrc.size(0)

        model.eval()
        val_loss_sum = 0.0
        val_n = 0
        with torch.no_grad():
            for bsrc, btgt in val_loader:
                bsrc, btgt = bsrc.to(device), btgt.to(device)
                tgt_in = btgt[:, :-1]
                tgt_out = btgt[:, 1:]
                logits = model(bsrc, tgt_in)
                loss = criterion(logits.reshape(-1, logits.size(-1)), tgt_out.reshape(-1))
                val_loss_sum += loss.item() * bsrc.size(0)
                val_n += bsrc.size(0)

        tr_loss = train_loss_sum / train_n
        vl_loss = val_loss_sum / val_n
        history.append(
            {
                "epoch": epoch,
                "train_loss": round(tr_loss, 4),
                "val_loss": round(vl_loss, 4),
            }
        )
        scheduler.step(vl_loss)
        print(
            f"  Epoch {epoch:02d}/{MAX_EPOCHS} | train_loss={tr_loss:.4f} | "
            f"val_loss={vl_loss:.4f} | lr={optimizer.param_groups[0]['lr']:.2e}",
            flush=True,
        )

        if vl_loss < best_val_loss - 1e-4:
            best_val_loss = vl_loss
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= PATIENCE:
                print(f"  Early stopping at epoch {epoch} (best epoch {best_epoch})")
                break

    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()

    # Held-out test evaluation with pure-Python LCS ROUGE-L
    prec_sum = rec_sum = f1_sum = 0.0
    sample_summaries: list[dict] = []
    seen_labels: set[str] = set()

    for row in test_rows:
        critique_input = f"{row['input_text']} {row['suggestion']}"
        src_ids = torch.tensor(
            tokenizer.encode(critique_input, MAX_LEN),
            dtype=torch.long,
            device=device,
        )
        pred_ids = model.generate(
            src_ids,
            bos_id=tokenizer.bos_id,
            eos_id=tokenizer.eos_id,
            max_new_tokens=24,
        )
        pred_text = tokenizer.decode(pred_ids)
        ref_text = row["critique_summary"]
        p, r, f1 = rouge_l_scores(pred_text, ref_text)
        prec_sum += p
        rec_sum += r
        f1_sum += f1

        if len(sample_summaries) < 5 and row["issue_label"] not in seen_labels:
            seen_labels.add(row["issue_label"])
            sample_summaries.append(
                {
                    "issue_label": row["issue_label"],
                    "input_critique": critique_input,
                    "reference_summary": ref_text,
                    "predicted_summary": pred_text,
                    "rouge_l_f1": round(f1, 4),
                }
            )

    n_test = len(test_rows)
    avg_p = prec_sum / n_test
    avg_r = rec_sum / n_test
    avg_f1 = f1_sum / n_test

    ckpt_path = MODELS_DIR / "seq2seq_summarizer.pt"
    torch.save(
        {
            "state_dict": best_state,
            "config": {
                "vocab_size": tokenizer.vocab_size,
                "d_model": D_MODEL,
                "num_heads": NUM_HEADS,
                "num_layers": NUM_LAYERS,
                "d_ff": D_FF,
                "max_len": MAX_LEN,
                "dropout": SEQ_DROPOUT,
                "pad_id": tokenizer.pad_id,
            },
        },
        ckpt_path,
    )
    elapsed = round(time.perf_counter() - t0, 2)
    print(f"  Saved {ckpt_path} | Test ROUGE-L F1={avg_f1:.4f} (P={avg_p:.4f}, R={avg_r:.4f}) | time={elapsed}s")

    return {
        "checkpoint": str(ckpt_path).replace("\\", "/"),
        "parameters": count_parameters(model),
        "best_epoch": best_epoch,
        "best_val_loss": round(best_val_loss, 4),
        "train_time_seconds": elapsed,
        "test_rouge_l": {
            "precision": round(avg_p, 4),
            "recall": round(avg_r, 4),
            "f1": round(avg_f1, 4),
        },
        "history": history,
        "sample_summaries": sample_summaries,
    }


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    EVAL_PATH.parent.mkdir(parents=True, exist_ok=True)
    device = torch.device("cpu")

    train_rows = load_csv(DATA_DIR / "train.csv")
    val_rows = load_csv(DATA_DIR / "val.csv")
    test_rows = load_csv(DATA_DIR / "test.csv")

    # Fit tokenizer strictly on training data only (prevent vocab leakage)
    train_texts: list[str] = ["issue: suggestion:"]
    for row in train_rows:
        train_texts.extend([row["input_text"], row["suggestion"], row["critique_summary"]])

    tokenizer = WordTokenizer().fit(train_texts, min_freq=MIN_FREQ)
    tok_path = MODELS_DIR / "module2_tokenizer.json"
    tokenizer.save(tok_path)
    print(
        f"Fitted tokenizer strictly on train.csv (min_freq={MIN_FREQ}) -> "
        f"vocab_size={tokenizer.vocab_size} | saved {tok_path}",
        flush=True,
    )

    encoder_results = train_encoder(train_rows, val_rows, test_rows, tokenizer, device)
    gc.collect()

    decoder_results = train_decoder(train_rows, val_rows, test_rows, tokenizer, device)
    gc.collect()

    seq2seq_results = train_seq2seq(train_rows, val_rows, test_rows, tokenizer, device)
    gc.collect()

    comparison: dict | None = None
    if BASELINE_PATH.exists():
        v1 = json.loads(BASELINE_PATH.read_text(encoding="utf-8"))
        comparison = {
            "baseline_file": str(BASELINE_PATH).replace("\\", "/"),
            "encoder_test_accuracy": {
                "v1_baseline": v1["encoder"]["test_accuracy"],
                "v2_optimized": encoder_results["test_accuracy"],
                "delta": round(encoder_results["test_accuracy"] - v1["encoder"]["test_accuracy"], 4),
            },
            "encoder_test_macro_f1": {
                "v1_baseline": v1["encoder"]["test_macro_f1"],
                "v2_optimized": encoder_results["test_macro_f1"],
                "delta": round(encoder_results["test_macro_f1"] - v1["encoder"]["test_macro_f1"], 4),
            },
            "decoder_best_val_perplexity": {
                "v1_baseline": v1["decoder"]["best_val_perplexity"],
                "v2_optimized": decoder_results["best_val_perplexity"],
                "delta": round(decoder_results["best_val_perplexity"] - v1["decoder"]["best_val_perplexity"], 2),
            },
            "seq2seq_test_rouge_l_f1": {
                "v1_baseline": v1["seq2seq"]["test_rouge_l"]["f1"],
                "v2_optimized": seq2seq_results["test_rouge_l"]["f1"],
                "delta": round(seq2seq_results["test_rouge_l"]["f1"] - v1["seq2seq"]["test_rouge_l"]["f1"], 4),
            },
            "vocab_size": {
                "v1_baseline": v1["dataset"]["vocab_size"],
                "v2_optimized": tokenizer.vocab_size,
                "delta": tokenizer.vocab_size - v1["dataset"]["vocab_size"],
            },
        }

    results = {
        "version": "v2_optimized",
        "device": str(device),
        "seed": SEED,
        "hyperparameters": {
            "num_layers": NUM_LAYERS,
            "num_heads": NUM_HEADS,
            "d_model": D_MODEL,
            "d_ff": D_FF,
            "max_len": MAX_LEN,
            "target_max_len": TGT_MAX_LEN,
            "batch_size": BATCH_SIZE,
            "optimizer": "AdamW",
            "learning_rate": LR,
            "lr_scheduler": "ReduceLROnPlateau(factor=0.5, patience=2)",
            "weight_decay": WEIGHT_DECAY,
            "label_smoothing_encoder": LABEL_SMOOTHING,
            "max_epochs": MAX_EPOCHS,
            "early_stopping_patience": PATIENCE,
            "encoder_dropout": ENCODER_DROPOUT,
            "encoder_pooling": "masked_mean",
            "decoder_seq2seq_dropout": SEQ_DROPOUT,
            "tokenizer_min_freq": MIN_FREQ,
        },
        "dataset": {
            "total_rows": len(train_rows) + len(val_rows) + len(test_rows),
            "train_rows": len(train_rows),
            "val_rows": len(val_rows),
            "test_rows": len(test_rows),
            "train_groups": len({r["split_group"] for r in train_rows}),
            "val_groups": len({r["split_group"] for r in val_rows}),
            "test_groups": len({r["split_group"] for r in test_rows}),
            "vocab_size": tokenizer.vocab_size,
        },
        "encoder": encoder_results,
        "decoder": decoder_results,
        "seq2seq": seq2seq_results,
    }
    if comparison is not None:
        results["baseline_vs_optimized"] = comparison

    EVAL_PATH.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"\nAll real training metrics saved to {EVAL_PATH}")


if __name__ == "__main__":
    main()
