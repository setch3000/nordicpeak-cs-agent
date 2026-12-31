"""Unit tests verifying ADK App wiring, model routing, persistent sessions, and async memory."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

from google.adk.agents import LlmAgent, SequentialAgent
from google.adk.agents.context_cache_config import ContextCacheConfig
from google.adk.apps.app import EventsCompactionConfig, ResumabilityConfig
from google.adk.memory.vertex_ai_memory_bank_service import VertexAiMemoryBankService
from google.adk.plugins.logging_plugin import LoggingPlugin
from google.adk.plugins.reflect_retry_tool_plugin import ReflectAndRetryToolPlugin
from google.adk.sessions.database_session_service import DatabaseSessionService
from google.adk.sessions.vertex_ai_session_service import VertexAiSessionService
from google.genai import types as genai_types

from cs_agent import app, root_agent
from cs_agent.config import Settings
from cs_agent.plugins.guardrail_plugin import PolicyGuardrailPlugin
from cs_agent.runtime import (
    create_memory_service,
    create_runner,
    create_session_service,
    flush_pending_memory_tasks,
    schedule_memory_consolidation_callback,
)
from cs_agent.schemas import ComplianceAuditResult


def test_app_wiring_compaction_cache_resumability_and_plugins() -> None:
    assert app.name == "cs_agent"
    assert app.root_agent is root_agent
    assert isinstance(app.events_compaction_config, EventsCompactionConfig)
    assert isinstance(app.context_cache_config, ContextCacheConfig)
    assert isinstance(app.resumability_config, ResumabilityConfig)
    assert app.resumability_config.is_resumable is True

    plugin_types = {type(p) for p in app.plugins}
    assert LoggingPlugin in plugin_types
    assert ReflectAndRetryToolPlugin in plugin_types
    assert PolicyGuardrailPlugin in plugin_types


def test_multi_agent_hierarchy_model_routing_and_output_schema() -> None:
    assert isinstance(root_agent, LlmAgent)
    assert root_agent.name == "cs_triage_coordinator"
    assert root_agent.model.model == "gemini-2.5-flash"
    assert len(root_agent.sub_agents) == 2

    knowledge_agent = root_agent.sub_agents[0]
    order_pipeline = root_agent.sub_agents[1]

    assert isinstance(knowledge_agent, LlmAgent)
    assert knowledge_agent.name == "knowledge_research_agent"
    assert knowledge_agent.model.model == "gemini-2.5-flash"
    assert knowledge_agent.output_key == "knowledge_research_summary"

    assert isinstance(order_pipeline, SequentialAgent)
    assert order_pipeline.name == "order_resolution_pipeline"
    assert len(order_pipeline.sub_agents) == 2

    order_action_agent = order_pipeline.sub_agents[0]
    compliance_critic = order_pipeline.sub_agents[1]

    assert isinstance(order_action_agent, LlmAgent)
    assert order_action_agent.name == "order_action_agent"
    assert order_action_agent.model.model == "gemini-2.5-pro"
    assert order_action_agent.output_key == "order_resolution_draft"

    # Dedicated non-tool compliance critic uses strict output_schema + focused state handoff
    assert isinstance(compliance_critic, LlmAgent)
    assert compliance_critic.name == "policy_compliance_critic"
    assert compliance_critic.model.model == "gemini-2.5-flash"
    assert compliance_critic.tools == []
    assert compliance_critic.output_schema is ComplianceAuditResult
    assert compliance_critic.include_contents == "none"

    # Every LlmAgent configures explicit Gemini safety_settings
    for llm_agent in (root_agent, knowledge_agent, order_action_agent, compliance_critic):
        safety = llm_agent.generate_content_config.safety_settings
        assert safety is not None and len(safety) >= 4


async def test_database_session_service_persists_across_instances(isolated_env: Path) -> None:
    db_url = f"sqlite+aiosqlite:///{(isolated_env / 'persist_sessions.db').as_posix()}"
    cfg = Settings(SESSION_DB_URL=db_url)

    service_1 = create_session_service(cfg)
    assert isinstance(service_1, DatabaseSessionService)
    created = await service_1.create_session(
        app_name="cs_agent",
        user_id="user-persist",
        state={"customer_tier": "Alpine Club"},
    )
    await service_1.close()

    # Open a brand-new DatabaseSessionService pointing at the same SQLite DB
    service_2 = create_session_service(cfg)
    loaded = await service_2.get_session(
        app_name="cs_agent",
        user_id="user-persist",
        session_id=created.id,
    )
    assert loaded is not None
    assert loaded.state["customer_tier"] == "Alpine Club"
    await service_2.close()


def test_vertex_ai_session_and_memory_service_selection() -> None:
    cfg = Settings(
        GOOGLE_CLOUD_PROJECT="demo-proj",
        GOOGLE_CLOUD_LOCATION="us-central1",
        GOOGLE_CLOUD_AGENT_ENGINE_ID="1234567890",
    )
    assert isinstance(create_session_service(cfg), VertexAiSessionService)
    assert isinstance(create_memory_service(cfg), VertexAiMemoryBankService)


async def test_async_memory_consolidation_callback_redacts_pii_off_request_path() -> None:
    stored_sessions: list[Any] = []

    class _SpyMemoryService:
        async def add_session_to_memory(self, session: Any) -> None:
            stored_sessions.append(session)

    session = SimpleNamespace(
        id="sess-mem-01",
        user_id="user-mem-01",
        state={"note": "Customer email is hiker@example.test"},
        events=[
            SimpleNamespace(
                content=genai_types.Content(
                    role="user",
                    parts=[genai_types.Part(text="My SSN is 123-45-6789 for NP-2026-1001")],
                )
            )
        ],
    )
    callback_ctx = SimpleNamespace(
        session=session,
        invocation_id="inv-mem-01",
        agent_name="cs_triage_coordinator",
        _invocation_context=SimpleNamespace(memory_service=_SpyMemoryService()),
    )

    result = await schedule_memory_consolidation_callback(callback_ctx)  # type: ignore[arg-type]
    assert result is None
    await flush_pending_memory_tasks()

    assert len(stored_sessions) == 1
    saved = stored_sessions[0]
    assert saved.state["note"] == "Customer email is [REDACTED_EMAIL]"
    assert "[REDACTED_SSN]" in saved.events[0].content.parts[0].text
    assert "123-45-6789" not in saved.events[0].content.parts[0].text
    assert "NP-2026-1001" in saved.events[0].content.parts[0].text


async def test_create_runner_wires_persistent_services(isolated_env: Path) -> None:
    runner = create_runner(Settings())
    assert runner.app is not None
    assert runner.app.name == "cs_agent"
    assert isinstance(runner.session_service, DatabaseSessionService)
    assert runner.memory_service is not None
    await runner.session_service.close()
