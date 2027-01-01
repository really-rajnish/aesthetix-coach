"""Shared strict Pydantic v2 request/response and error contracts."""

from typing import Optional

from pydantic import BaseModel, ConfigDict, Field


class TextRequest(BaseModel):
    """Standard text query request for design critique and Q&A endpoints."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    question: str = Field(
        ...,
        min_length=5,
        max_length=500,
        description="Design critique or visual design question (5–500 characters).",
    )
    context: Optional[str] = Field(
        default=None,
        max_length=500,
        description="Optional context about the design artifact, audience, or constraints.",
    )


class TextResponse(BaseModel):
    """Standard structured explanation response for text critique endpoints."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    explanation: str = Field(
        ...,
        min_length=10,
        description="Clear, rubric-aligned design critique or explanation.",
    )
    example: str = Field(
        ...,
        min_length=10,
        description="Concrete, actionable example illustrating the recommendation.",
    )


class ErrorDetail(BaseModel):
    """Machine-readable error code and human-readable message."""

    model_config = ConfigDict(extra="forbid")

    code: str = Field(..., description="Standardized error code (e.g., INVALID_INPUT).")
    message: str = Field(..., description="Human-readable description of the error.")


class ErrorResponse(BaseModel):
    """Standardized error envelope returned across all API services."""

    model_config = ConfigDict(extra="forbid")

    success: bool = Field(default=False, description="Always false for error responses.")
    error: ErrorDetail = Field(..., description="Structured error details.")
    request_id: str = Field(..., description="Unique request correlation identifier.")
