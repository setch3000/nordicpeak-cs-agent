"""Shared pytest fixtures providing isolated SQLite stores and clean settings."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest

from cs_agent.config import reset_settings_cache
from cs_agent.security.pii_redactor import reset_pii_redactor_cache
from cs_agent.security.secrets import reset_secret_provider_cache
from cs_agent.storage.knowledge_store import reset_knowledge_store_cache
from cs_agent.storage.order_store import reset_order_store_cache


@pytest.fixture(autouse=True)
def isolated_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[Path]:
    """Point all persistent SQLite paths to an isolated temp directory per test."""
    knowledge_db = tmp_path / "knowledge.db"
    orders_db = tmp_path / "orders.db"
    sessions_db = tmp_path / "sessions.db"
    memory_db = tmp_path / "memory.db"

    monkeypatch.setenv("KNOWLEDGE_DB_PATH", knowledge_db.as_posix())
    monkeypatch.setenv("ORDERS_DB_PATH", orders_db.as_posix())
    monkeypatch.setenv("SESSION_DB_URL", f"sqlite+aiosqlite:///{sessions_db.as_posix()}")
    monkeypatch.setenv("MEMORY_DB_PATH", memory_db.as_posix())
    monkeypatch.setenv("ENABLE_CLOUD_LOGGING", "false")
    monkeypatch.setenv("ENABLE_CLOUD_TRACE", "false")
    monkeypatch.setenv("USE_CLOUD_DLP", "false")
    monkeypatch.setenv("USE_SECRET_MANAGER", "false")
    monkeypatch.delenv("VERTEX_SEARCH_DATASTORE_ID", raising=False)
    monkeypatch.delenv("MODEL_ARMOR_TEMPLATE", raising=False)
    monkeypatch.delenv("GOOGLE_CLOUD_AGENT_ENGINE_ID", raising=False)

    reset_settings_cache()
    reset_knowledge_store_cache()
    reset_order_store_cache()
    reset_pii_redactor_cache()
    reset_secret_provider_cache()

    yield tmp_path

    reset_settings_cache()
    reset_knowledge_store_cache()
    reset_order_store_cache()
    reset_pii_redactor_cache()
    reset_secret_provider_cache()
