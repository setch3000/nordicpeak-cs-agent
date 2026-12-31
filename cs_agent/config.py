"""Centralized configuration for the NordicPeak Outdoor Gear CS multi-agent system.

All model IDs, policy thresholds, persistence URLs, and optional Google Cloud
integration flags are read from environment variables with external-safe defaults.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = REPO_ROOT / ".data"
DEFAULT_SEED_KNOWLEDGE_DIR = REPO_ROOT / "data" / "knowledge"
DEFAULT_SEED_ORDERS_PATH = REPO_ROOT / "data" / "orders" / "synthetic_orders.json"


class Settings(BaseSettings):
    """Runtime settings for NordicPeak CS Agent.

    Supports both local development (SQLite persistence + regex PII redaction +
    local JSON logs) and GCP production (Cloud SQL, Vertex AI Agent Engine,
    Cloud Logging, Cloud Trace, Cloud DLP, Model Armor, Secret Manager).
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )

    # Application identity (MUST match package directory basename for ADK eval/web)
    app_name: str = Field(default="cs_agent")
    service_name: str = Field(default="nordicpeak-cs-agent")
    environment: str = Field(default="development", alias="ENVIRONMENT")

    # Strategic model routing (public Gemini model IDs only)
    fast_model: str = Field(default="gemini-2.5-flash", alias="FAST_MODEL")
    reasoning_model: str = Field(default="gemini-2.5-pro", alias="REASONING_MODEL")

    # Policy thresholds
    max_refund_amount_usd: float = Field(
        default=500.0, gt=0.0, alias="MAX_REFUND_AMOUNT_USD"
    )
    hitl_refund_threshold_usd: float = Field(
        default=50.0, ge=0.0, alias="HITL_REFUND_THRESHOLD_USD"
    )
    return_window_days: int = Field(default=30, gt=0, alias="RETURN_WINDOW_DAYS")
    damaged_return_window_days: int = Field(
        default=90, gt=0, alias="DAMAGED_RETURN_WINDOW_DAYS"
    )

    # Persistence configuration
    session_db_url: str = Field(
        default=f"sqlite+aiosqlite:///{(DEFAULT_DATA_DIR / 'sessions.db').as_posix()}",
        alias="SESSION_DB_URL",
    )
    knowledge_db_path: str = Field(
        default=(DEFAULT_DATA_DIR / "knowledge.db").as_posix(),
        alias="KNOWLEDGE_DB_PATH",
    )
    orders_db_path: str = Field(
        default=(DEFAULT_DATA_DIR / "orders.db").as_posix(),
        alias="ORDERS_DB_PATH",
    )
    memory_db_path: str = Field(
        default=(DEFAULT_DATA_DIR / "memory.db").as_posix(),
        alias="MEMORY_DB_PATH",
    )
    seed_knowledge_dir: str = Field(
        default=DEFAULT_SEED_KNOWLEDGE_DIR.as_posix(),
        alias="SEED_KNOWLEDGE_DIR",
    )
    seed_orders_path: str = Field(
        default=DEFAULT_SEED_ORDERS_PATH.as_posix(),
        alias="SEED_ORDERS_PATH",
    )

    # GCP / Vertex AI settings (all optional for local/CI execution)
    gcp_project: str | None = Field(default=None, alias="GOOGLE_CLOUD_PROJECT")
    gcp_location: str = Field(default="us-central1", alias="GOOGLE_CLOUD_LOCATION")
    use_vertex_ai: bool = Field(default=False, alias="GOOGLE_GENAI_USE_VERTEXAI")
    agent_engine_id: str | None = Field(
        default=None, alias="GOOGLE_CLOUD_AGENT_ENGINE_ID"
    )
    agent_engine_location: str | None = Field(
        default=None, alias="GOOGLE_CLOUD_AGENT_ENGINE_LOCATION"
    )
    vertex_search_datastore_id: str | None = Field(
        default=None, alias="VERTEX_SEARCH_DATASTORE_ID"
    )
    model_armor_template: str | None = Field(
        default=None, alias="MODEL_ARMOR_TEMPLATE"
    )

    # Observability & security flags (lazy cloud clients; safe offline defaults)
    enable_cloud_logging: bool = Field(default=False, alias="ENABLE_CLOUD_LOGGING")
    enable_cloud_trace: bool = Field(default=False, alias="ENABLE_CLOUD_TRACE")
    otel_console_export: bool = Field(default=False, alias="OTEL_CONSOLE_EXPORT")
    otel_exporter_otlp_endpoint: str | None = Field(
        default=None, alias="OTEL_EXPORTER_OTLP_ENDPOINT"
    )
    use_cloud_dlp: bool = Field(default=False, alias="USE_CLOUD_DLP")
    use_secret_manager: bool = Field(default=False, alias="USE_SECRET_MANAGER")
    enable_context_cache: bool = Field(default=True, alias="ENABLE_CONTEXT_CACHE")
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")

    # History compaction & context caching parameters
    compaction_interval: int = Field(default=6, gt=0, alias="COMPACTION_INTERVAL")
    compaction_overlap_size: int = Field(
        default=2, ge=0, alias="COMPACTION_OVERLAP_SIZE"
    )
    context_cache_min_tokens: int = Field(
        default=2048, ge=0, alias="CONTEXT_CACHE_MIN_TOKENS"
    )
    context_cache_ttl_seconds: int = Field(
        default=1800, gt=0, alias="CONTEXT_CACHE_TTL_SECONDS"
    )
    context_cache_intervals: int = Field(
        default=10, ge=1, le=100, alias="CONTEXT_CACHE_INTERVALS"
    )

    @field_validator("fast_model", "reasoning_model")
    @classmethod
    def _validate_public_model_id(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Model ID must be a non-empty string.")
        return cleaned

    @field_validator(
        "gcp_project",
        "agent_engine_id",
        "agent_engine_location",
        "vertex_search_datastore_id",
        "model_armor_template",
        "otel_exporter_otlp_endpoint",
        mode="before",
    )
    @classmethod
    def _empty_string_to_none(cls, value: str | None) -> str | None:
        if isinstance(value, str) and not value.strip():
            return None
        return value


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached singleton Settings instance."""
    return Settings()


def reset_settings_cache() -> None:
    """Clear the cached Settings singleton (primarily for test isolation)."""
    get_settings.cache_clear()
