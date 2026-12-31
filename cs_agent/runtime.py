"""Persistent runtime wiring: SessionService, MemoryService, Runner, and async memory.

Supports:
- Production Postgres / Cloud SQL via ``DatabaseSessionService(db_url=SESSION_DB_URL)``
- Local dev SQLite fallback via ``DatabaseSessionService(db_url="sqlite+aiosqlite:///...")``
- Vertex AI Agent Engine managed sessions & memory via ``VertexAiSessionService``
  and ``VertexAiMemoryBankService`` when ``GOOGLE_CLOUD_AGENT_ENGINE_ID`` is set.
- Off-request-path async memory consolidation via ``asyncio.create_task(...)``
  with mandatory PII redaction before calling ``memory_service.add_session_to_memory``.
"""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from typing import Any

from google.adk.agents.callback_context import CallbackContext
from google.adk.memory.base_memory_service import BaseMemoryService
from google.adk.memory.in_memory_memory_service import InMemoryMemoryService
from google.adk.runners import Runner
from google.adk.sessions.base_session_service import BaseSessionService
from google.adk.sessions.in_memory_session_service import InMemorySessionService
from google.genai import types as genai_types

from cs_agent.config import Settings, get_settings
from cs_agent.observability.logging_config import configure_logging
from cs_agent.observability.tracing import configure_tracing
from cs_agent.security.pii_redactor import PIIRedactor, get_pii_redactor

logger = logging.getLogger("cs_agent.runtime")

_BACKGROUND_MEMORY_TASKS: set[asyncio.Task[Any]] = set()


def _ensure_sqlite_parent_dir(db_url: str) -> None:
    """Create parent directory if ``db_url`` points to a local SQLite file."""
    if not db_url.startswith("sqlite"):
        return
    if ":memory:" in db_url:
        return
    # Format: sqlite+aiosqlite:///relative/or/abs/path.db or sqlite:////abs/path.db
    parts = db_url.split(":///", maxsplit=1)
    if len(parts) != 2:
        return
    raw_path = parts[1]
    if not raw_path:
        return
    Path(raw_path).parent.mkdir(parents=True, exist_ok=True)


def create_session_service(settings: Settings | None = None) -> BaseSessionService:
    """Instantiate the persistent ADK session service for the current environment.

    Selection priority:
    1. ``VertexAiSessionService`` when ``GOOGLE_CLOUD_AGENT_ENGINE_ID`` is set.
    2. ``InMemorySessionService`` ONLY when explicitly configured via ``SESSION_DB_URL=memory://``.
    3. ``DatabaseSessionService`` (Cloud SQL Postgres in prod, SQLite via aiosqlite in dev).
    """
    cfg = settings or get_settings()

    if cfg.agent_engine_id:
        from google.adk.sessions.vertex_ai_session_service import VertexAiSessionService

        location = cfg.agent_engine_location or cfg.gcp_location
        logger.info(
            "Initializing VertexAiSessionService for Agent Engine.",
            extra={
                "event": "session_service_init",
                "details": {"backend": "vertex_ai", "location": location},
            },
        )
        return VertexAiSessionService(
            project=cfg.gcp_project,
            location=location,
            agent_engine_id=cfg.agent_engine_id,
        )

    db_url = cfg.session_db_url
    if db_url.startswith("memory://"):
        return InMemorySessionService()

    _ensure_sqlite_parent_dir(db_url)
    from google.adk.sessions.database_session_service import DatabaseSessionService

    backend = "postgres" if db_url.startswith("postgresql") else "sqlite"
    logger.info(
        "Initializing persistent DatabaseSessionService.",
        extra={"event": "session_service_init", "details": {"backend": backend}},
    )
    return DatabaseSessionService(db_url=db_url)


def create_memory_service(settings: Settings | None = None) -> BaseMemoryService:
    """Instantiate the persistent ADK memory service for cross-session recall.

    Selection priority:
    1. ``VertexAiMemoryBankService`` when ``GOOGLE_CLOUD_AGENT_ENGINE_ID`` is set.
    2. ``InMemoryMemoryService`` ONLY when explicitly configured via ``MEMORY_DB_PATH=memory://``.
    3. ADK's persistent ``SqliteMemoryService`` backed by local SQLite file.
    """
    cfg = settings or get_settings()

    if cfg.agent_engine_id:
        from google.adk.memory.vertex_ai_memory_bank_service import (
            VertexAiMemoryBankService,
        )

        location = cfg.agent_engine_location or cfg.gcp_location
        logger.info(
            "Initializing VertexAiMemoryBankService for Agent Engine.",
            extra={
                "event": "memory_service_init",
                "details": {"backend": "vertex_ai_memory_bank", "location": location},
            },
        )
        return VertexAiMemoryBankService(
            project=cfg.gcp_project,
            location=location,
            agent_engine_id=cfg.agent_engine_id,
        )

    if cfg.memory_db_path == "memory://":
        return InMemoryMemoryService()

    db_path = Path(cfg.memory_db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        from google.adk.memory._sqlite_memory_service import SqliteMemoryService

        logger.info(
            "Initializing persistent SqliteMemoryService.",
            extra={"event": "memory_service_init", "details": {"backend": "sqlite"}},
        )
        return SqliteMemoryService(db_path=db_path)
    except Exception:
        return InMemoryMemoryService()


async def consolidate_session_memory_async(
    *,
    session: Any,
    memory_service: BaseMemoryService,
    redactor: PIIRedactor | None = None,
    invocation_id: str | None = None,
    agent_name: str | None = None,
) -> None:
    """Scrub PII from a session copy and persist it to ``memory_service`` asynchronously."""
    active_redactor = redactor or get_pii_redactor()
    session_id = getattr(session, "id", None)
    user_id = getattr(session, "user_id", None)
    try:
        redacted_session = active_redactor.redact_session_copy(session)
        await memory_service.add_session_to_memory(redacted_session)
        logger.info(
            "Completed background PII-redacted memory consolidation.",
            extra={
                "event": "memory_consolidation_complete",
                "session_id": session_id,
                "user_id": user_id,
                "invocation_id": invocation_id,
                "agent_name": agent_name,
            },
        )
    except Exception as exc:
        logger.warning(
            "Background memory consolidation failed.",
            extra={
                "event": "memory_consolidation_error",
                "session_id": session_id,
                "user_id": user_id,
                "invocation_id": invocation_id,
                "agent_name": agent_name,
                "details": {"error": type(exc).__name__},
            },
        )


async def schedule_memory_consolidation_callback(
    callback_context: CallbackContext,
) -> genai_types.Content | None:
    """ADK ``after_agent_callback`` scheduling memory consolidation off the request path.

    Spawns an ``asyncio.Task`` calling ``memory_service.add_session_to_memory(...)``
    after scrubbing all session text and state through ``PIIRedactor``.
    """
    invocation_ctx = getattr(callback_context, "_invocation_context", None)
    memory_service = getattr(invocation_ctx, "memory_service", None)
    session = getattr(callback_context, "session", None)

    if memory_service is None or session is None:
        return None

    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return None

    task = loop.create_task(
        consolidate_session_memory_async(
            session=session,
            memory_service=memory_service,
            invocation_id=getattr(callback_context, "invocation_id", None),
            agent_name=getattr(callback_context, "agent_name", None),
        ),
        name=f"memory-consolidation-{getattr(session, 'id', 'unknown')}",
    )
    _BACKGROUND_MEMORY_TASKS.add(task)
    task.add_done_callback(_BACKGROUND_MEMORY_TASKS.discard)
    return None


async def flush_pending_memory_tasks() -> None:
    """Await all currently scheduled background memory consolidation tasks."""
    if not _BACKGROUND_MEMORY_TASKS:
        return
    pending = list(_BACKGROUND_MEMORY_TASKS)
    await asyncio.gather(*pending, return_exceptions=True)


def create_runner(
    settings: Settings | None = None,
    *,
    session_service: BaseSessionService | None = None,
    memory_service: BaseMemoryService | None = None,
) -> Runner:
    """Build a production-wired ADK Runner with persistent session & memory stores."""
    from cs_agent.agent import build_app

    cfg = settings or get_settings()
    configure_logging(cfg)
    configure_tracing(cfg)

    adk_app = build_app(cfg)
    resolved_session = session_service or create_session_service(cfg)
    resolved_memory = memory_service or create_memory_service(cfg)

    return Runner(
        app=adk_app,
        session_service=resolved_session,
        memory_service=resolved_memory,
        auto_create_session=True,
    )
