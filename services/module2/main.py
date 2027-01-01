"""FastAPI service for Module 2 — Custom PyTorch Transformers."""

from __future__ import annotations

import logging
import time
import uuid
from pathlib import Path
from typing import Optional

import torch
import torch.nn.functional as F
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from services.module2.data.tokenizer import WordTokenizer, tokenize_text
from services.module2.decoder.model import TransformerDecoderGenerator
from services.module2.encoder.model import TransformerEncoderClassifier
from services.module2.seq2seq.model import TransformerSeq2SeqSummarizer
from shared.schemas.common import ErrorDetail, ErrorResponse

logger = logging.getLogger("aesthetix.module2")

MODELS_DIR = Path("models")
TOKENIZER_PATH = MODELS_DIR / "module2_tokenizer.json"
ENCODER_PATH = MODELS_DIR / "encoder_classifier.pt"
DECODER_PATH = MODELS_DIR / "decoder_generator.pt"
SEQ2SEQ_PATH = MODELS_DIR / "seq2seq_summarizer.pt"


class ModelUnavailableError(Exception):
    """Raised when a trained Module 2 checkpoint or tokenizer is missing."""

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


class ClassifyRequest(BaseModel):
    """Input payload for 7-class design issue classification."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    text: str = Field(..., min_length=5, max_length=500)


class ClassifyResponse(BaseModel):
    """Predicted design issue label with confidence and class probability map."""

    model_config = ConfigDict(extra="forbid")

    issue_label: str
    confidence: float
    class_probabilities: dict[str, float]


class GenerateRequest(BaseModel):
    """Input payload for causal suggestion generation."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    issue_text: str = Field(..., min_length=5, max_length=500)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    top_k: Optional[int] = Field(default=20, ge=1, le=100)
    top_p: Optional[float] = Field(default=0.9, gt=0.0, le=1.0)


class GenerateResponse(BaseModel):
    """Generated actionable design suggestion."""

    model_config = ConfigDict(extra="forbid")

    suggestion: str


class SummarizeRequest(BaseModel):
    """Input payload for Seq2Seq critique summarization."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    critique_text: str = Field(..., min_length=10, max_length=1000)


class SummarizeResponse(BaseModel):
    """Concise critique summary produced by the Seq2Seq Transformer."""

    model_config = ConfigDict(extra="forbid")

    summary: str


class _ModelBundle:
    """Lazy CPU model & tokenizer cache."""

    def __init__(self) -> None:
        self._tokenizer: WordTokenizer | None = None
        self._encoder: tuple[TransformerEncoderClassifier, list[str]] | None = None
        self._decoder: TransformerDecoderGenerator | None = None
        self._seq2seq: TransformerSeq2SeqSummarizer | None = None

    def get_tokenizer(self) -> WordTokenizer:
        if self._tokenizer is None:
            if not TOKENIZER_PATH.exists():
                raise ModelUnavailableError("Tokenizer artifact models/module2_tokenizer.json not found.")
            self._tokenizer = WordTokenizer.load(TOKENIZER_PATH)
        return self._tokenizer

    def get_encoder(self) -> tuple[TransformerEncoderClassifier, list[str]]:
        if self._encoder is None:
            if not ENCODER_PATH.exists():
                raise ModelUnavailableError("Encoder checkpoint models/encoder_classifier.pt not found.")
            ckpt = torch.load(ENCODER_PATH, map_location="cpu", weights_only=True)
            cfg = ckpt["config"]
            classes = cfg["classes"]
            model = TransformerEncoderClassifier(
                vocab_size=cfg["vocab_size"],
                num_classes=cfg["num_classes"],
                d_model=cfg["d_model"],
                num_heads=cfg["num_heads"],
                num_layers=cfg["num_layers"],
                d_ff=cfg["d_ff"],
                max_len=cfg["max_len"],
                dropout=cfg["dropout"],
                pad_id=cfg["pad_id"],
            )
            model.load_state_dict(ckpt["state_dict"])
            model.eval()
            self._encoder = (model, classes)
        return self._encoder

    def get_decoder(self) -> TransformerDecoderGenerator:
        if self._decoder is None:
            if not DECODER_PATH.exists():
                raise ModelUnavailableError("Decoder checkpoint models/decoder_generator.pt not found.")
            ckpt = torch.load(DECODER_PATH, map_location="cpu", weights_only=True)
            cfg = ckpt["config"]
            model = TransformerDecoderGenerator(
                vocab_size=cfg["vocab_size"],
                d_model=cfg["d_model"],
                num_heads=cfg["num_heads"],
                num_layers=cfg["num_layers"],
                d_ff=cfg["d_ff"],
                max_len=cfg["max_len"],
                dropout=cfg["dropout"],
                pad_id=cfg["pad_id"],
            )
            model.load_state_dict(ckpt["state_dict"])
            model.eval()
            self._decoder = model
        return self._decoder

    def get_seq2seq(self) -> TransformerSeq2SeqSummarizer:
        if self._seq2seq is None:
            if not SEQ2SEQ_PATH.exists():
                raise ModelUnavailableError("Seq2Seq checkpoint models/seq2seq_summarizer.pt not found.")
            ckpt = torch.load(SEQ2SEQ_PATH, map_location="cpu", weights_only=True)
            cfg = ckpt["config"]
            model = TransformerSeq2SeqSummarizer(
                vocab_size=cfg["vocab_size"],
                d_model=cfg["d_model"],
                num_heads=cfg["num_heads"],
                num_layers=cfg["num_layers"],
                d_ff=cfg["d_ff"],
                max_len=cfg["max_len"],
                dropout=cfg["dropout"],
                pad_id=cfg["pad_id"],
            )
            model.load_state_dict(ckpt["state_dict"])
            model.eval()
            self._seq2seq = model
        return self._seq2seq


bundle = _ModelBundle()

app = FastAPI(
    title="Aesthetix Coach — Module 2 (Custom Transformers)",
    description="CPU-friendly custom PyTorch Encoder, Decoder, and Seq2Seq design critique service.",
    version="0.1.0",
)


def _get_or_create_request_id(request: Request) -> str:
    rid = getattr(request.state, "request_id", None)
    if not rid:
        rid = f"req_{uuid.uuid4().hex[:12]}"
        request.state.request_id = rid
    return rid


def _elapsed_ms_header(request: Request) -> str:
    start = getattr(request.state, "start_time", None)
    if start is None:
        return "0.00"
    return f"{(time.perf_counter() - start) * 1000:.2f}"


def _error_json(request: Request, status_code: int, code: str, message: str) -> JSONResponse:
    rid = _get_or_create_request_id(request)
    payload = ErrorResponse(
        success=False,
        error=ErrorDetail(code=code, message=message),
        request_id=rid,
    )
    return JSONResponse(
        status_code=status_code,
        content=payload.model_dump(),
        headers={
            "X-Request-ID": rid,
            "X-Process-Time-Ms": _elapsed_ms_header(request),
        },
    )


@app.middleware("http")
async def add_traceability_headers(request: Request, call_next):
    rid = f"req_{uuid.uuid4().hex[:12]}"
    request.state.request_id = rid
    request.state.start_time = time.perf_counter()
    response = await call_next(request)
    response.headers["X-Request-ID"] = rid
    response.headers["X-Process-Time-Ms"] = f"{(time.perf_counter() - request.state.start_time) * 1000:.2f}"
    return response


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
    details = []
    for err in exc.errors():
        loc = ".".join(str(p) for p in err.get("loc", []) if p != "body")
        msg = err.get("msg", "Invalid value")
        details.append(f"{loc}: {msg}" if loc else msg)
    summary = "; ".join(details) if details else "Request payload failed validation."
    return _error_json(request, 422, "INVALID_INPUT", summary)


@app.exception_handler(ModelUnavailableError)
async def model_unavailable_handler(request: Request, exc: ModelUnavailableError) -> JSONResponse:
    return _error_json(request, 503, "MODEL_UNAVAILABLE", exc.message)


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    rid = _get_or_create_request_id(request)
    logger.error("Unhandled Module 2 error [%s]: %s", rid, type(exc).__name__)
    return _error_json(request, 500, "INTERNAL_ERROR", "An unexpected internal error occurred.")


@app.get("/health", tags=["Health"])
async def health_check() -> dict:
    return {
        "status": "healthy",
        "service": "module2",
        "device": "cpu",
        "models_available": {
            "tokenizer": TOKENIZER_PATH.exists(),
            "encoder": ENCODER_PATH.exists(),
            "decoder": DECODER_PATH.exists(),
            "seq2seq": SEQ2SEQ_PATH.exists(),
        },
    }


@app.post(
    "/m2/classify",
    response_model=ClassifyResponse,
    tags=["Module 2"],
    responses={422: {"model": ErrorResponse}, 503: {"model": ErrorResponse}},
)
async def classify_issue(payload: ClassifyRequest) -> ClassifyResponse:
    tokenizer = bundle.get_tokenizer()
    model, classes = bundle.get_encoder()

    ids = tokenizer.encode(payload.text, max_len=model.max_len, add_cls=True)
    tensor = torch.tensor([ids], dtype=torch.long)
    with torch.no_grad():
        logits = model(tensor)[0]
        probs = F.softmax(logits, dim=-1).tolist()

    best_idx = max(range(len(probs)), key=lambda i: probs[i])
    prob_map = {cls_name: round(float(probs[i]), 4) for i, cls_name in enumerate(classes)}
    return ClassifyResponse(
        issue_label=classes[best_idx],
        confidence=round(float(probs[best_idx]), 4),
        class_probabilities=prob_map,
    )


@app.post(
    "/m2/generate",
    response_model=GenerateResponse,
    tags=["Module 2"],
    responses={422: {"model": ErrorResponse}, 503: {"model": ErrorResponse}},
)
async def generate_suggestion(payload: GenerateRequest) -> GenerateResponse:
    tokenizer = bundle.get_tokenizer()
    model = bundle.get_decoder()

    prompt_str = f"issue: {payload.issue_text} suggestion:"
    prompt_ids = [tokenizer.bos_id] + [
        tokenizer.vocab.get(tok, tokenizer.unk_id) for tok in tokenize_text(prompt_str)
    ]
    prompt_tensor = torch.tensor(prompt_ids, dtype=torch.long)
    torch.manual_seed(42)
    gen_ids = model.generate(
        prompt_tensor,
        eos_id=tokenizer.eos_id,
        max_new_tokens=36,
        greedy=(payload.temperature == 0.0),
        temperature=payload.temperature,
        top_k=payload.top_k,
        top_p=payload.top_p,
    )
    suggestion = tokenizer.decode(gen_ids).strip()
    if not suggestion:
        suggestion = "Increase visual clarity, contrast, and spacing consistency around this element."
    return GenerateResponse(suggestion=suggestion)


@app.post(
    "/m2/summarize",
    response_model=SummarizeResponse,
    tags=["Module 2"],
    responses={422: {"model": ErrorResponse}, 503: {"model": ErrorResponse}},
)
async def summarize_critique(payload: SummarizeRequest) -> SummarizeResponse:
    tokenizer = bundle.get_tokenizer()
    model = bundle.get_seq2seq()

    src_ids = torch.tensor(
        tokenizer.encode(payload.critique_text, max_len=model.max_len),
        dtype=torch.long,
    )
    pred_ids = model.generate(
        src_ids,
        bos_id=tokenizer.bos_id,
        eos_id=tokenizer.eos_id,
        max_new_tokens=24,
    )
    summary = tokenizer.decode(pred_ids).strip()
    if not summary:
        summary = "Refine hierarchy, contrast, spacing, and alignment consistently."
    return SummarizeResponse(summary=summary)
