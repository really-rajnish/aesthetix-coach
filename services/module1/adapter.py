"""Provider-agnostic LLM adapter for Module 1 text-based design critique."""

from __future__ import annotations

import json
import re
from typing import Optional

import httpx
from pydantic import ValidationError

from shared.config.settings import get_settings
from shared.schemas.common import TextResponse

_PLACEHOLDER_API_KEYS = {
    "",
    "your-api-key-here",
    "replace-with-api-key",
    "changeme",
    "placeholder",
}

_GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/models"

_CODE_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*\n?(.*?)\n?\s*```\s*$", re.DOTALL | re.IGNORECASE)
_QUESTION_RE = re.compile(r"User question:\s*(.+)", re.IGNORECASE)
_CONTEXT_RE = re.compile(r"Additional context:\s*(.+)", re.IGNORECASE)


class ModelServiceError(Exception):
    """Domain exception mapped cleanly to standardized ErrorResponse envelopes."""

    def __init__(self, code: str, message: str, status_code: int) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code


def _is_placeholder_key(api_key: str) -> bool:
    normalized = api_key.strip().lower()
    return normalized in _PLACEHOLDER_API_KEYS or normalized.startswith("your-")


def _strip_code_fences(raw_text: str) -> str:
    """Remove surrounding markdown code fences before JSON parsing."""
    text = raw_text.strip()
    match = _CODE_FENCE_RE.match(text)
    if match:
        return match.group(1).strip()
    return text


def _build_prompt(question: str, context: Optional[str] = None) -> str:
    """Build a strict JSON-enforcing visual design critique prompt."""
    context_line = f"Additional context: {context}\n" if context else ""
    return (
        "You are Aesthetix Coach, an expert visual design critique mentor.\n"
        "Respond with ONLY a valid JSON object matching this exact schema:\n"
        '{"explanation": "<clear rubric-aligned critique, min 10 chars>", '
        '"example": "<concrete actionable design example, min 10 chars>"}\n'
        "Do not include markdown code fences, commentary, or extra keys.\n\n"
        f"User question: {question}\n"
        f"{context_line}"
    )


def _build_repair_prompt(
    question: str,
    context: Optional[str],
    bad_output: str,
    validation_error: str,
) -> str:
    """Build a single-step JSON repair prompt for malformed first-attempt output."""
    context_line = f"Additional context: {context}\n" if context else ""
    return (
        "Your previous response could not be validated as required JSON.\n"
        "Return ONLY a valid JSON object with exact keys "
        '"explanation" (string, min 10 characters) and "example" (string, min 10 characters).\n'
        "Do not include markdown fences or extra keys.\n\n"
        f"Validation error: {validation_error}\n"
        f"Invalid output: {bad_output[:800]}\n\n"
        f"Original user question: {question}\n"
        f"{context_line}"
    )


def _build_mock_response(prompt: str) -> str:
    """Return a realistic, keyword- and context-aware mock JSON critique offline."""
    q_match = _QUESTION_RE.search(prompt)
    c_match = _CONTEXT_RE.search(prompt)
    question_text = (q_match.group(1).strip() if q_match else prompt).lower()
    context_text = c_match.group(1).strip() if c_match else ""
    combined = f"{question_text} {context_text.lower()}"
    context_clean = context_text.rstrip(".")
    ctx_note = (
        f" Tailoring this to your context ({context_clean}), keep the core task flow clear "
        "and maintain consistent legibility at the primary viewing size."
        if context_clean
        else ""
    )

    if any(k in combined for k in ("hierarchy", "focal", "emphasis", "headline", "priority")):
        payload = {
            "explanation": (
                "Visual hierarchy guides the viewer's eye in order of importance using scale, weight, "
                "contrast, and placement. Without a clear primary focal point, headlines, body copy, "
                f"and calls to action compete for attention equally.{ctx_note}"
            ),
            "example": (
                "Set the primary headline to 40px Bold with tight tracking (-0.02em), the supporting "
                "subheading to 20px Medium at 80% opacity, and body copy to 16px Regular, leaving at "
                "least 24px of clear space above your primary CTA button."
            ),
        }
    elif any(k in combined for k in ("contrast", "wcag", "color", "colour", "accessib", "legib")):
        payload = {
            "explanation": (
                "Strong luminance contrast ensures text and UI controls remain readable across screens "
                "and lighting conditions. WCAG 2.1 AA requires at least a 4.5:1 ratio for normal text "
                f"and 3:1 for large text (18pt/24px or 14pt/18.66px bold) and interactive graphics.{ctx_note}"
            ),
            "example": (
                "Replace light-gray body text (#9CA3AF) on a white background (#FFFFFF, ~2.5:1) with "
                "slate charcoal (#334155 on #FFFFFF, ~10.4:1), and verify accent buttons with white "
                "labels use a deeper shade such as #1D4ED8 (~6.7:1)."
            ),
        }
    elif any(k in combined for k in ("typography", "font", "typeface", "pair", "leading", "kerning")):
        payload = {
            "explanation": (
                "Effective typography pairing creates distinction while preserving harmony—typically "
                "limiting a design to two complementary typefaces with deliberate differences in x-height, "
                f"weight, or classification, plus comfortable line length (50–75 characters).{ctx_note}"
            ),
            "example": (
                "Pair a geometric sans-serif display heading (e.g., Space Grotesk SemiBold, 1.15 line-height) "
                "with a clean humanist body font (e.g., Inter Regular, 16px, 1.55 line-height) and "
                "avoid mixing two similar sans-serifs at near-identical sizes."
            ),
        }
    elif any(k in combined for k in ("spacing", "whitespace", "white space", "padding", "margin", "clutter")):
        payload = {
            "explanation": (
                "Consistent spacing and generous whitespace group related elements (Law of Proximity) "
                "and reduce cognitive load. Ad-hoc pixel gaps make interfaces feel crowded and uneven, "
                f"weakening scannability across sections.{ctx_note}"
            ),
            "example": (
                "Adopt an 8px spacing scale: use 8px between a label and its input, 16px between "
                "related form fields, 24px inside card padding, and 48–64px between major page sections."
            ),
        }
    elif any(k in combined for k in ("alignment", "grid", "column", "baseline", "snap")):
        payload = {
            "explanation": (
                "Grid alignment establishes invisible structural edges that make layouts feel intentional, "
                "orderly, and effortless to scan. Mixing centered headers with left-aligned body blocks "
                f"without a shared column rail breaks visual continuity.{ctx_note}"
            ),
            "example": (
                "Place content on a 12-column desktop grid (max-width 1200px, 24px gutters, 32px side "
                "margins) and snap headings, card edges, and CTA buttons cleanly to shared left column lines."
            ),
        }
    elif any(k in combined for k in ("composition", "balance", "layout", "symmetry", "thirds")):
        payload = {
            "explanation": (
                "Balanced composition distributes visual weight—color density, imagery, and text mass—"
                "across the canvas so the layout neither tips heavily to one side nor feels static. "
                f"Asymmetric balance anchored on a focal quadrant keeps modern layouts dynamic.{ctx_note}"
            ),
            "example": (
                "Use a 7:5 asymmetric hero split: place headline and CTA in the left 7 columns with "
                "generous padding, and balance them with a high-contrast visual card in the right 5 columns."
            ),
        }
    else:
        payload = {
            "explanation": (
                "Evaluate the design along four core rubric pillars: visual hierarchy (clear focal "
                "order), contrast and accessibility (WCAG AA readability), consistent spacing (8px rhythm), "
                f"and grid alignment (shared visual edges).{ctx_note}"
            ),
            "example": (
                "Audit one screen by blurring it slightly (squint test): confirm the headline and primary "
                "CTA stand out first, then tighten alignment to a 12-column grid and bump low-contrast "
                "text above a 4.5:1 ratio."
            ),
        }

    return json.dumps(payload)


async def _call_gemini(prompt: str, api_key: str, model: str, timeout_seconds: float) -> str:
    """Call Gemini generateContent REST API using httpx.AsyncClient."""
    url = f"{_GEMINI_BASE_URL}/{model}:generateContent"
    headers = {
        "Content-Type": "application/json",
        "x-goog-api-key": api_key,
    }
    body = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": 0.3,
            "responseMimeType": "application/json",
        },
    }

    async with httpx.AsyncClient(timeout=timeout_seconds) as client:
        response = await client.post(url, headers=headers, json=body)
        response.raise_for_status()
        data = response.json()

    try:
        text = data["candidates"][0]["content"]["parts"][0]["text"]
    except (KeyError, IndexError, TypeError) as exc:
        raise ModelServiceError(
            code="MODEL_OUTPUT_INVALID",
            message="Upstream LLM response did not contain a valid text candidate.",
            status_code=502,
        ) from exc

    if not isinstance(text, str) or not text.strip():
        raise ModelServiceError(
            code="MODEL_OUTPUT_INVALID",
            message="Upstream LLM returned an empty response.",
            status_code=502,
        )
    return text


async def _call_provider(prompt: str) -> str:
    """Dispatch prompt to the configured LLM provider (mock by default)."""
    current = get_settings()
    provider = current.llm_provider.strip().lower()

    if provider == "mock" or _is_placeholder_key(current.llm_api_key):
        return _build_mock_response(prompt)

    if provider == "gemini":
        return await _call_gemini(
            prompt=prompt,
            api_key=current.llm_api_key.strip(),
            model=current.llm_model.strip(),
            timeout_seconds=current.llm_timeout_seconds,
        )

    raise ModelServiceError(
        code="PROVIDER_ERROR",
        message=f"Unsupported LLM provider configuration: '{provider}'.",
        status_code=502,
    )


async def _invoke_provider_safely(prompt: str) -> str:
    """Invoke _call_provider and map network/HTTP errors into ModelServiceError."""
    try:
        return await _call_provider(prompt)
    except ModelServiceError:
        raise
    except httpx.TimeoutException as exc:
        raise ModelServiceError(
            code="MODEL_TIMEOUT",
            message="The LLM provider request timed out. Please try again.",
            status_code=504,
        ) from exc
    except httpx.HTTPStatusError as exc:
        status = exc.response.status_code if exc.response is not None else "unknown"
        raise ModelServiceError(
            code="PROVIDER_ERROR",
            message=f"Upstream LLM provider returned HTTP {status}.",
            status_code=502,
        ) from exc
    except httpx.RequestError as exc:
        raise ModelServiceError(
            code="PROVIDER_ERROR",
            message="Unable to reach the upstream LLM provider.",
            status_code=502,
        ) from exc


def _parse_and_validate(raw_output: str) -> TextResponse:
    """Strip optional markdown fences, parse JSON, and validate TextResponse."""
    cleaned = _strip_code_fences(raw_output)
    parsed = json.loads(cleaned)
    return TextResponse.model_validate(parsed)


async def generate_design_answer(question: str, context: Optional[str] = None) -> TextResponse:
    """Generate a strictly validated TextResponse with controlled 1-step JSON repair."""
    prompt = _build_prompt(question=question, context=context)
    first_raw = await _invoke_provider_safely(prompt)

    try:
        return _parse_and_validate(first_raw)
    except (json.JSONDecodeError, ValidationError) as first_exc:
        repair_prompt = _build_repair_prompt(
            question=question,
            context=context,
            bad_output=first_raw,
            validation_error=str(first_exc),
        )
        second_raw = await _invoke_provider_safely(repair_prompt)

        try:
            return _parse_and_validate(second_raw)
        except (json.JSONDecodeError, ValidationError) as second_exc:
            raise ModelServiceError(
                code="MODEL_OUTPUT_INVALID",
                message="Model output remained invalid after one JSON repair attempt.",
                status_code=502,
            ) from second_exc
