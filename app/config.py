"""Application configuration and logging setup."""

import logging
from functools import lru_cache
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Environment-backed application settings."""

    APP_NAME: str = "AI Personal Assistant"
    APP_ENV: str = "development"
    APP_VERSION: str = "0.1.0"

    DATABASE_URL: str = "sqlite:///./assistant.db"

    GEMINI_API_KEY: str = ""
    GEMINI_MODEL: str = "gemini-3.1-flash-lite"
    GEMINI_FALLBACK_MODELS: list[str] = Field(
        default_factory=lambda: [
            "gemini-3.1-flash-lite-preview",
            "gemini-3-flash-preview",
            "gemini-flash-lite-latest",
        ]
    )
    LLM_TIMEOUT_SECONDS: int = 15

    DEFAULT_TIMEZONE: str = "Asia/Karachi"
    CONTEXT_MESSAGE_LIMIT: int = 10
    LOG_LEVEL: str = "INFO"
    REQUIRE_AUTH: bool = False

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings."""
    return Settings()


def setup_logging(log_level: str = "INFO") -> None:
    """Configure root logging format and level."""
    numeric_level = getattr(logging, log_level.upper(), logging.INFO)
    logging.basicConfig(
        level=numeric_level,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    )
