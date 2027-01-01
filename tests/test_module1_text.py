"""Comprehensive automated tests for Module 1 (POST /m1/text & GET /health)."""

from __future__ import annotations

import json

import httpx
from fastapi.testclient import TestClient

from services.module1 import adapter
from services.module1.main import app

client = TestClient(app)


def test_health_returns_200_with_traceability_headers() -> None:
    """GET /health reports healthy status, service metadata, and trace headers."""
    response = client.get("/health")
    assert response.status_code == 200

    body = response.json()
    assert body["status"] == "healthy"
    assert body["service"] == "module1"
    assert body["provider"] in {"mock", "gemini"}

    req_id = response.headers.get("X-Request-ID")
    proc_time = response.headers.get("X-Process-Time-Ms")
    assert req_id is not None and req_id.startswith("req_") and len(req_id) == 16
    assert proc_time is not None and float(proc_time) >= 0.0


def test_m1_text_valid_question_and_context_returns_200() -> None:
    """POST /m1/text returns valid TextResponse for question-only and with context."""
    # Without optional context
    resp_basic = client.post(
        "/m1/text",
        json={"question": "How can I improve visual hierarchy on this landing page?"},
    )
    assert resp_basic.status_code == 200
    data_basic = resp_basic.json()
    assert set(data_basic.keys()) == {"explanation", "example"}
    assert len(data_basic["explanation"]) >= 10
    assert len(data_basic["example"]) >= 10
    assert resp_basic.headers.get("X-Request-ID", "").startswith("req_")
    assert float(resp_basic.headers.get("X-Process-Time-Ms", "-1")) >= 0.0

    # With optional context
    resp_ctx = client.post(
        "/m1/text",
        json={
            "question": "Is my gray caption text meeting WCAG contrast standards?",
            "context": "Mobile fintech onboarding screen.",
        },
    )
    assert resp_ctx.status_code == 200
    data_ctx = resp_ctx.json()
    assert set(data_ctx.keys()) == {"explanation", "example"}
    assert "Mobile fintech onboarding screen" in data_ctx["explanation"]


def test_m1_text_invalid_inputs_return_422_error_envelope() -> None:
    """Short questions and extra forbidden fields return 422 INVALID_INPUT."""
    for payload in (
        {"question": "hi"},
        {"question": "Check spacing between cards.", "unexpected": "forbidden"},
    ):
        response = client.post("/m1/text", json=payload)
        assert response.status_code == 422
        body = response.json()
        assert body["success"] is False
        assert body["error"]["code"] == "INVALID_INPUT"
        assert isinstance(body["error"]["message"], str) and body["error"]["message"]
        assert body["request_id"] == response.headers.get("X-Request-ID")


def test_m1_text_repairs_malformed_json_on_second_attempt(monkeypatch) -> None:
    """Malformed output on attempt 1 triggers one repair prompt and succeeds with 200."""
    calls: list[str] = []

    async def fake_provider(prompt: str) -> str:
        calls.append(prompt)
        if len(calls) == 1:
            return "Sorry, here is plain text instead of valid JSON {broken"
        return json.dumps(
            {
                "explanation": "Use clear weight and size jumps between headings and body text.",
                "example": "Set H1 to 36px Bold and paragraph copy to 16px Regular with 1.5 line height.",
            }
        )

    monkeypatch.setattr(adapter, "_call_provider", fake_provider)

    response = client.post(
        "/m1/text",
        json={"question": "How do I repair weak hierarchy in a poster layout?"},
    )
    assert response.status_code == 200
    assert len(calls) == 2
    assert "Validation error:" in calls[1]
    body = response.json()
    assert "weight and size" in body["explanation"]
    assert "36px Bold" in body["example"]


def test_m1_text_fails_with_502_when_repair_also_invalid(monkeypatch) -> None:
    """Malformed output on both attempts returns 502 MODEL_OUTPUT_INVALID."""
    calls = 0

    async def always_bad_provider(prompt: str) -> str:
        nonlocal calls
        calls += 1
        return '{"explanation": "too short"}'

    monkeypatch.setattr(adapter, "_call_provider", always_bad_provider)

    response = client.post(
        "/m1/text",
        json={"question": "What grid alignment should I use for cards?"},
    )
    assert response.status_code == 502
    assert calls == 2
    body = response.json()
    assert body["success"] is False
    assert body["error"]["code"] == "MODEL_OUTPUT_INVALID"
    assert body["request_id"] == response.headers.get("X-Request-ID")


def test_m1_text_maps_timeout_to_504(monkeypatch) -> None:
    """Simulated httpx timeout returns 504 MODEL_TIMEOUT."""

    async def timeout_provider(prompt: str) -> str:
        raise httpx.ReadTimeout("Upstream model timed out")

    monkeypatch.setattr(adapter, "_call_provider", timeout_provider)

    response = client.post(
        "/m1/text",
        json={"question": "How do I improve whitespace across dashboard widgets?"},
    )
    assert response.status_code == 504
    body = response.json()
    assert body["success"] is False
    assert body["error"]["code"] == "MODEL_TIMEOUT"
    assert body["request_id"] == response.headers.get("X-Request-ID")
