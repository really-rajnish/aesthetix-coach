"""Shared application settings loaded cleanly from environment / .env."""

from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Lightweight environment configuration shared across services."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    llm_provider: str = Field(
        default="mock",
        description="LLM backend provider: 'mock' (offline CPU-safe) or 'gemini'.",
    )
    llm_api_key: str = Field(
        default="",
        description="API key for live LLM providers (never logged or returned).",
    )
    llm_model: str = Field(
        default="gemini-2.5-flash",
        description="Target model identifier for live LLM provider calls.",
    )
    llm_timeout_seconds: float = Field(
        default=15.0,
        gt=0,
        description="HTTP timeout in seconds for upstream LLM calls.",
    )
    app_env: str = Field(
        default="development",
        description="Runtime environment label (development, test, production).",
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()


settings = get_settings()
