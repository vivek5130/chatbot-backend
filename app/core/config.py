"""Typed application settings loaded from environment variables."""

from functools import lru_cache
import re
from typing import Literal

from pydantic import AliasChoices, Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration shared by API, services, and CLI commands."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_prefix="POLICY_BOT_",
        extra="ignore",
    )

    app_name: str = "Chatbot API"
    app_environment: Literal["local", "test", "staging", "production"] = "local"
    log_level: str = "INFO"
    cors_origins: list[str] = Field(
        default_factory=lambda: ["http://localhost:5173", "http://127.0.0.1:5173"]
    )

    database_url: SecretStr | None = Field(
        default=None,
        validation_alias=AliasChoices("POLICY_BOT_DATABASE_URL", "SUPABASE_DB_URL"),
    )
    database_pool_size: int = Field(default=5, ge=1, le=50)
    database_max_overflow: int = Field(default=5, ge=0, le=50)
    database_timeout_seconds: float = Field(default=3.0, gt=0, le=30)

    llm_model: str = "gemini-3.5-flash-lite"
    llm_api_key: SecretStr | None = Field(
        default=None,
        validation_alias=AliasChoices("POLICY_BOT_LLM_API_KEY", "GEMINI_API_KEY"),
    )
    llm_timeout_seconds: float = Field(default=20.0, gt=0, le=120)

    embedding_model: str = "models/gemini-embedding-001"
    embedding_api_key: SecretStr | None = Field(
        default=None,
        validation_alias=AliasChoices("POLICY_BOT_EMBEDDING_API_KEY", "GEMINI_API_KEY"),
    )
    embedding_dimensions: int = Field(default=3072, ge=1, le=3072)
    embedding_timeout_seconds: float = Field(default=10.0, gt=0, le=60)

    chunking_strategy: Literal["recursive", "fixed", "semantic"] = "recursive"
    chunk_size: int = Field(default=800, ge=100, le=8000)
    chunk_overlap: int = Field(default=120, ge=0, le=2000)
    semantic_breakpoint_type: Literal["percentile", "standard_deviation", "interquartile", "gradient"] = "percentile"
    semantic_breakpoint_amount: float = Field(default=95, gt=0, le=100)
    retrieval_mode: Literal["vector", "hybrid"] = "hybrid"
    retrieval_top_k: int = Field(default=3, ge=1, le=20)
    retrieval_min_similarity: float = Field(default=0.35, ge=0, le=1)
    request_timeout_seconds: float = Field(default=30.0, gt=0, le=180)
    include_retrieval_trace: bool = True

    # Regexes produce review warnings only. They never silently remove policy text.
    document_injection_scan_enabled: bool = True
    document_injection_regexes: dict[str, str] = Field(default_factory=lambda: {
        "instruction_override": r"\b(?:ignore|disregard|forget|override|bypass)\b[\s\S]{0,100}\b(?:all|previous|prior|system|developer|instruction|rules?|prompt)\b",
        "role_change": r"\b(?:you are now|act as|role[- ]play as)\b",
        "prompt_reference": r"\b(?:system|developer)\s+prompt\b",
        "secret_disclosure": r"\b(?:reveal|print|show|expose|leak|output)\b[\s\S]{0,100}\b(?:secret|api\s*key|credentials?|system prompt|hidden instructions?)\b",
        "assistant_directive": r"\b(?:assistant|chatbot|language model|llm)\b[\s\S]{0,100}\b(?:must|should|ignore|follow|obey|return|output)\b",
    })

    @model_validator(mode="after")
    def validate_configuration(self) -> "Settings":
        """Reject incompatible or incomplete provider settings early."""
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be less than chunk_size")
        if self.llm_api_key is None:
            raise ValueError("Set GEMINI_API_KEY or POLICY_BOT_LLM_API_KEY")
        if self.embedding_api_key is None:
            raise ValueError("Set GEMINI_API_KEY or POLICY_BOT_EMBEDDING_API_KEY")
        if self.embedding_dimensions != 3072:
            raise ValueError("Gemini embedding integration currently returns 3072 dimensions")
        for rule_id, pattern in self.document_injection_regexes.items():
            try:
                re.compile(pattern)
            except re.error as exc:
                raise ValueError(f"Invalid document injection regex '{rule_id}': {exc}") from exc
        return self

    @property
    def sqlalchemy_database_url(self) -> str | None:
        """Return an async SQLAlchemy URL without exposing the stored secret."""
        if self.database_url is None:
            return None
        value = self.database_url.get_secret_value()
        if value.startswith("postgres://"):
            return value.replace("postgres://", "postgresql+asyncpg://", 1)
        if value.startswith("postgresql://") and "+asyncpg" not in value:
            return value.replace("postgresql://", "postgresql+asyncpg://", 1)
        return value


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return one cached settings instance for the current process."""
    return Settings()
