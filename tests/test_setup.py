"""Phase 1 baseline smoke tests for repository setup and shared contracts."""

import json

import pytest
from pydantic import ValidationError

from shared.schemas.common import ErrorDetail, ErrorResponse, TextRequest, TextResponse


def test_common_schemas_import_cleanly() -> None:
    """Ensure shared.schemas.common exports all required Pydantic v2 models."""
    assert TextRequest is not None
    assert TextResponse is not None
    assert ErrorDetail is not None
    assert ErrorResponse is not None


def test_text_request_rejects_short_question() -> None:
    """Questions shorter than 5 characters (including whitespace) must fail validation."""
    with pytest.raises(ValidationError):
        TextRequest(question="Hi!")

    with pytest.raises(ValidationError):
        TextRequest(question="    ")


def test_text_request_accepts_valid_payload() -> None:
    """Valid question and optional context pass strict validation."""
    req = TextRequest(
        question="How can I improve visual hierarchy on this poster?",
        context="University tech fest poster targeting first-year students.",
    )
    assert req.question == "How can I improve visual hierarchy on this poster?"
    assert req.context == "University tech fest poster targeting first-year students."


def test_text_request_forbids_extra_fields() -> None:
    """Strict model rejects undeclared payload fields."""
    with pytest.raises(ValidationError):
        TextRequest(question="Check spacing between headings.", unexpected="value")


def test_text_response_serializes_to_valid_json() -> None:
    """TextResponse serializes to valid JSON with expected fields."""
    resp = TextResponse(
        explanation="Increase contrast between the headline and body copy for faster scanning.",
        example="Use a 36px bold dark-navy title paired with 16px regular slate body text.",
    )
    payload = json.loads(resp.model_dump_json())

    assert set(payload.keys()) == {"explanation", "example"}
    assert len(payload["explanation"]) >= 10
    assert len(payload["example"]) >= 10


def test_error_response_serializes_to_valid_json() -> None:
    """ErrorResponse serializes to valid JSON with standardized envelope fields."""
    err = ErrorResponse(
        error=ErrorDetail(
            code="INVALID_INPUT",
            message="Question must contain at least 5 characters.",
        ),
        request_id="req-phase1-smoke-001",
    )
    payload = json.loads(err.model_dump_json())

    assert set(payload.keys()) == {"success", "error", "request_id"}
    assert payload["success"] is False
    assert payload["error"] == {
        "code": "INVALID_INPUT",
        "message": "Question must contain at least 5 characters.",
    }
    assert payload["request_id"] == "req-phase1-smoke-001"
