"""FastAPI application for Module 1 — Text-Based Visual Design Critique."""

from __future__ import annotations

import logging
import time
import uuid

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from services.module1.adapter import ModelServiceError, generate_design_answer
from shared.config.settings import settings
from shared.schemas.common import ErrorDetail, ErrorResponse, TextRequest, TextResponse

logger = logging.getLogger("aesthetix.module1")

app = FastAPI(
    title="Aesthetix Coach — Module 1 (Text Critique)",
    description="Existing AI text-based visual design critique service (Problem Statement #47).",
    version="0.1.0",
)


def _get_or_create_request_id(request: Request) -> str:
    request_id = getattr(request.state, "request_id", None)
    if not request_id:
        request_id = f"req_{uuid.uuid4().hex[:12]}"
        request.state.request_id = request_id
    return request_id


def _elapsed_ms_header(request: Request) -> str:
    start_time = getattr(request.state, "start_time", None)
    if start_time is None:
        return "0.00"
    return f"{(time.perf_counter() - start_time) * 1000:.2f}"


def _error_json_response(
    request: Request,
    status_code: int,
    code: str,
    message: str,
) -> JSONResponse:
    request_id = _get_or_create_request_id(request)
    payload = ErrorResponse(
        success=False,
        error=ErrorDetail(code=code, message=message),
        request_id=request_id,
    )
    return JSONResponse(
        status_code=status_code,
        content=payload.model_dump(),
        headers={
            "X-Request-ID": request_id,
            "X-Process-Time-Ms": _elapsed_ms_header(request),
        },
    )


@app.middleware("http")
async def add_traceability_headers(request: Request, call_next):
    """Attach X-Request-ID and X-Process-Time-Ms headers to every response."""
    request_id = f"req_{uuid.uuid4().hex[:12]}"
    request.state.request_id = request_id
    request.state.start_time = time.perf_counter()

    response = await call_next(request)
    elapsed_ms = (time.perf_counter() - request.state.start_time) * 1000
    response.headers["X-Request-ID"] = request_id
    response.headers["X-Process-Time-Ms"] = f"{elapsed_ms:.2f}"
    return response


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
    """Return standardized ErrorResponse (422 INVALID_INPUT) for schema failures."""
    details = []
    for err in exc.errors():
        loc = ".".join(str(part) for part in err.get("loc", []) if part != "body")
        msg = err.get("msg", "Invalid value")
        details.append(f"{loc}: {msg}" if loc else msg)
    summary = "; ".join(details) if details else "Request payload failed validation."
    return _error_json_response(
        request=request,
        status_code=422,
        code="INVALID_INPUT",
        message=summary,
    )


@app.exception_handler(ModelServiceError)
async def model_service_exception_handler(request: Request, exc: ModelServiceError) -> JSONResponse:
    """Return standardized ErrorResponse for mapped LLM adapter errors."""
    return _error_json_response(
        request=request,
        status_code=exc.status_code,
        code=exc.code,
        message=exc.message,
    )


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """Catch unexpected errors without leaking stack traces or secrets."""
    request_id = _get_or_create_request_id(request)
    logger.error("Unhandled error [%s]: %s", request_id, type(exc).__name__)
    return _error_json_response(
        request=request,
        status_code=500,
        code="INTERNAL_ERROR",
        message="An unexpected internal error occurred.",
    )


@app.get("/health", tags=["Health"])
async def health_check() -> dict[str, str]:
    """Return basic service health and configured LLM provider mode."""
    return {
        "status": "healthy",
        "service": "module1",
        "provider": settings.llm_provider,
    }


@app.post(
    "/m1/text",
    response_model=TextResponse,
    tags=["Module 1"],
    responses={
        422: {"model": ErrorResponse, "description": "Validation error (INVALID_INPUT)"},
        502: {"model": ErrorResponse, "description": "Invalid model output or provider error"},
        504: {"model": ErrorResponse, "description": "Upstream model timeout (MODEL_TIMEOUT)"},
        500: {"model": ErrorResponse, "description": "Internal server error (INTERNAL_ERROR)"},
    },
)
async def critique_text(payload: TextRequest) -> TextResponse:
    """Generate a structured visual design critique from a text question."""
    return await generate_design_answer(
        question=payload.question,
        context=payload.context,
    )
