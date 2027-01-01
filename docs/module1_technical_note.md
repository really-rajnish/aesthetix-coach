# Module 1 Technical Note — Text-Based Visual Design Critique

**Service:** `services/module1/` (`POST /m1/text`, `GET /health`)  
**Course:** `25CS2207E – Generative AI and AI Platform Engineering` (Problem Statement #47)  
**Branch:** `feat/module1-text`

---

## 1. Purpose & Scope

Module 1 provides the **Existing AI (text-based)** critique endpoint for Aesthetix Coach (DesignMentor AI). Learners submit a visual design question (plus optional artifact context) and receive a strictly validated, rubric-aligned JSON critique containing both an `explanation` and an actionable `example`.

This phase implements text-only critique (`POST /m1/text`) and service health (`GET /health`). Audio, video, and image endpoints are intentionally deferred to later phases.

---

## 2. Adapter Architecture

Provider-specific logic is isolated in [`services/module1/adapter.py`](../services/module1/adapter.py) behind a single async boundary:

```text
Client Request
    │
    ▼
FastAPI Route (services/module1/main.py)
  ├─ Middleware attaches X-Request-ID (req_<12-hex>) & X-Process-Time-Ms
  ├─ Pydantic v2 validates TextRequest (5–500 chars, extra="forbid")
    │
    ▼
generate_design_answer(question, context)
  ├─ _build_prompt() -> strict JSON contract prompt
  ├─ _invoke_provider_safely() -> wraps _call_provider(prompt)
  │     ├─ mode = "mock"   -> offline, keyword- & context-aware JSON
  │     └─ mode = "gemini" -> httpx.AsyncClient POST generateContent
  ├─ _strip_code_fences() + json.loads() + TextResponse.model_validate()
  └─ On JSONDecodeError / ValidationError:
        └─ 1 controlled repair call (_build_repair_prompt) -> re-validate
              └─ Still invalid -> ModelServiceError("MODEL_OUTPUT_INVALID", 502)
```

Because route handlers depend only on `generate_design_answer(...)`, swapping LLM providers or adding fallbacks requires editing only the adapter — zero route changes.

---

## 3. Configuration (`shared/config/settings.py`)

Settings load cleanly from `.env` via `pydantic_settings.BaseSettings` (`extra="ignore"` so future service variables do not interfere):

| Variable | Default | Description |
| --- | --- | --- |
| `LLM_PROVIDER` | `"mock"` | Backend mode: `"mock"` (offline CPU-safe) or `"gemini"` |
| `LLM_API_KEY` | `""` | API key for Gemini (sent via `x-goog-api-key` header, never URL or logs) |
| `LLM_MODEL` | `"gemini-2.5-flash"` | Target Gemini model ID for `generateContent` |
| `LLM_TIMEOUT_SECONDS` | `15.0` | Timeout in seconds enforced on `httpx.AsyncClient` |
| `APP_ENV` | `"development"` | Environment label (`development`, `test`, `production`) |

> If `LLM_PROVIDER=gemini` is set with an empty or placeholder API key (`your-api-key-here`, `your-*`), the adapter safely falls back to `"mock"` mode so local demos and CI remain resilient.

### Gemini REST Request Parameters
- Endpoint: `https://generativelanguage.googleapis.com/v1beta/models/{llm_model}:generateContent`
- `generationConfig.responseMimeType`: `"application/json"`
- `generationConfig.temperature`: `0.3`
- Auth header: `x-goog-api-key` (never embedded in the query string)

---

## 4. Controlled 1-Step JSON Repair Flow

1. **Attempt 1:** Invoke `_call_provider(prompt)`, strip optional markdown fences (```` ```json ... ``` ````), parse with `json.loads`, and validate strictly against `TextResponse`.
2. **Repair Attempt (max 1):** If `json.JSONDecodeError` or `pydantic.ValidationError` occurs, build a targeted repair prompt containing the validation error message and truncated invalid output, asking the model to return **only** valid JSON with exact keys `explanation` and `example` (each ≥ 10 characters).
3. **Final Failure:** If attempt 2 still fails validation or JSON parsing, raise `ModelServiceError("MODEL_OUTPUT_INVALID", ..., 502)`. No infinite retry loops occur.

---

## 5. Standardized Error Codes & Traceability

Every response attaches:
- `X-Request-ID`: `req_<12-char-hex>` (also mirrored in `ErrorResponse.request_id`)
- `X-Process-Time-Ms`: request latency in milliseconds

Global exception handlers guarantee every failure returns the exact `ErrorResponse` JSON envelope with **no leaked stack traces or API keys**:

| Error Code | HTTP Status | Trigger |
| --- | --- | --- |
| `INVALID_INPUT` | `422` | `RequestValidationError` (e.g., short question `< 5` chars, missing required field, extra forbidden field) |
| `MODEL_OUTPUT_INVALID` | `502` | Malformed/non-compliant model output after 1 JSON repair attempt, or missing candidate text |
| `PROVIDER_ERROR` | `502` | Upstream non-2xx HTTP status, network/connection failure, or unsupported provider name |
| `MODEL_TIMEOUT` | `504` | `httpx.TimeoutException` exceeding `LLM_TIMEOUT_SECONDS` |
| `INTERNAL_ERROR` | `500` | Any unexpected unhandled exception (safe generic message returned) |

---

## 6. Evaluation Evidence

Five curated Review-1 test cases (hierarchy, WCAG contrast, typography pairing, whitespace/spacing, and grid alignment — 3 with optional context) are saved in:
- [`data/evaluation/module1_text_examples.json`](../data/evaluation/module1_text_examples.json)

---

## 7. Running & Testing Locally (Swagger UI)

Start Module 1 on port `8001` (works offline in `mock` mode):

```bash
uvicorn services.module1.main:app --reload --port 8001
```

Then open:
- **Swagger UI:** `http://localhost:8001/docs`
- **Health check:** `http://localhost:8001/health`

Run the automated test suite:

```bash
python -m pytest -v
```
