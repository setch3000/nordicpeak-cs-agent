"""Production FastAPI server wiring ADK web/API routes with persistent stores and tracing."""

from __future__ import annotations

import os
from pathlib import Path

from fastapi import FastAPI
from google.adk.cli.fast_api import get_fast_api_app

from cs_agent.config import get_settings
from cs_agent.observability.logging_config import configure_logging
from cs_agent.observability.tracing import configure_tracing
from cs_agent.security.secrets import get_secret_provider


def create_fastapi_app() -> FastAPI:
    """Create the production FastAPI app backed by persistent session and memory stores."""
    settings = get_settings()
    configure_logging(settings)
    configure_tracing(settings)

    # Resolve GEMINI_API_KEY / SESSION_DB_URL via Secret Manager when enabled in GCP
    secret_provider = get_secret_provider(settings)
    if not settings.use_vertex_ai and not os.environ.get("GEMINI_API_KEY"):
        api_key = secret_provider.get_secret("gemini-api-key", env_var="GEMINI_API_KEY")
        if api_key:
            os.environ["GEMINI_API_KEY"] = api_key

    session_uri = (
        f"agentengine://{settings.agent_engine_id}"
        if settings.agent_engine_id
        else secret_provider.get_secret(
            "session-db-url",
            env_var="SESSION_DB_URL",
            default=settings.session_db_url,
        )
    )
    if settings.agent_engine_id:
        memory_uri: str | None = f"agentengine://{settings.agent_engine_id}"
    elif settings.memory_db_path == "memory://":
        memory_uri = "memory://"
    else:
        memory_path = Path(settings.memory_db_path).resolve()
        memory_path.parent.mkdir(parents=True, exist_ok=True)
        memory_uri = f"sqlite:///{memory_path.as_posix()}"

    agents_dir = Path(__file__).resolve().parent.parent.as_posix()
    fastapi_app = get_fast_api_app(
        agents_dir=agents_dir,
        session_service_uri=session_uri,
        memory_service_uri=memory_uri,
        trace_to_cloud=settings.enable_cloud_trace,
        otel_to_cloud=settings.enable_cloud_trace,
        web=os.environ.get("ENABLE_ADK_WEB_UI", "true").lower() == "true",
        auto_create_session=True,
    )

    @fastapi_app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok", "service": settings.service_name}

    return fastapi_app


fastapi_app: FastAPI = create_fastapi_app()
