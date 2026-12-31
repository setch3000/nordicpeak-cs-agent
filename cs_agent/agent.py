"""Multi-agent Customer Support architecture and ADK App assembly.

Hierarchy:
- ``cs_triage_coordinator`` (FAST_MODEL: gemini-2.5-flash)
  ├── ``knowledge_research_agent`` (FAST_MODEL: gemini-2.5-flash)
  └── ``order_resolution_pipeline`` (SequentialAgent)
        ├── ``order_action_agent`` (REASONING_MODEL: gemini-2.5-pro, HITL tools)
        └── ``policy_compliance_critic`` (FAST_MODEL: gemini-2.5-flash, NO tools, output_schema=ComplianceAuditResult)

Exports both ``root_agent`` and ``app = App(name="cs_agent", ...)`` as required
by ``adk web``, ``adk eval``, and ``AgentEvaluator``. Importing this module makes
zero network calls and requires zero API keys or GCP credentials.
"""

from __future__ import annotations

from google.adk.agents import LlmAgent, SequentialAgent
from google.adk.agents.context_cache_config import ContextCacheConfig
from google.adk.apps import App
from google.adk.apps.app import EventsCompactionConfig, ResumabilityConfig
from google.adk.apps.llm_event_summarizer import LlmEventSummarizer
from google.adk.models import Gemini
from google.adk.plugins.logging_plugin import LoggingPlugin
from google.adk.plugins.reflect_retry_tool_plugin import ReflectAndRetryToolPlugin
from google.genai import types as genai_types

from cs_agent.config import Settings, get_settings
from cs_agent.observability.logging_config import configure_logging
from cs_agent.plugins.guardrail_plugin import (
    PolicyGuardrailPlugin,
    agent_before_model_guardrail,
    agent_before_tool_guardrail,
    agent_on_tool_error_callback,
    initialize_session_state_callback,
)
from cs_agent.prompts import (
    COORDINATOR_INSTRUCTION,
    KNOWLEDGE_RESEARCH_INSTRUCTION,
    ORDER_ACTION_INSTRUCTION,
    POLICY_COMPLIANCE_CRITIC_INSTRUCTION,
)
from cs_agent.runtime import schedule_memory_consolidation_callback
from cs_agent.schemas import ComplianceAuditResult
from cs_agent.security.pii_redactor import get_pii_redactor
from cs_agent.tools.knowledge_tools import build_knowledge_tools
from cs_agent.tools.order_tools import build_order_tools


def _build_safety_settings() -> list[genai_types.SafetySetting]:
    """Explicit Gemini safety thresholds enforced on every LLM agent."""
    return [
        genai_types.SafetySetting(
            category=genai_types.HarmCategory.HARM_CATEGORY_HARASSMENT,
            threshold=genai_types.HarmBlockThreshold.BLOCK_MEDIUM_AND_ABOVE,
        ),
        genai_types.SafetySetting(
            category=genai_types.HarmCategory.HARM_CATEGORY_HATE_SPEECH,
            threshold=genai_types.HarmBlockThreshold.BLOCK_MEDIUM_AND_ABOVE,
        ),
        genai_types.SafetySetting(
            category=genai_types.HarmCategory.HARM_CATEGORY_SEXUALLY_EXPLICIT,
            threshold=genai_types.HarmBlockThreshold.BLOCK_MEDIUM_AND_ABOVE,
        ),
        genai_types.SafetySetting(
            category=genai_types.HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT,
            threshold=genai_types.HarmBlockThreshold.BLOCK_MEDIUM_AND_ABOVE,
        ),
    ]


def _build_generate_config(*, temperature: float) -> genai_types.GenerateContentConfig:
    return genai_types.GenerateContentConfig(
        temperature=temperature,
        safety_settings=_build_safety_settings(),
        http_options=genai_types.HttpOptions(timeout=60_000),
    )


def _build_gemini_model(model_name: str) -> Gemini:
    return Gemini(
        model=model_name,
        retry_options=genai_types.HttpRetryOptions(attempts=3),
    )


def create_knowledge_research_agent(settings: Settings) -> LlmAgent:
    """Create the specialist agent for document ingestion and grounded FAQ lookup."""
    return LlmAgent(
        name="knowledge_research_agent",
        model=_build_gemini_model(settings.fast_model),
        description=(
            "Ingests uploaded NordicPeak policy/product documents (Markdown, JSON, text) "
            "and searches the persistent knowledge base to answer FAQ, warranty, shipping, "
            "return policy, and product catalog questions with citations."
        ),
        instruction=KNOWLEDGE_RESEARCH_INSTRUCTION,
        tools=build_knowledge_tools(settings),
        output_key="knowledge_research_summary",
        generate_content_config=_build_generate_config(temperature=0.1),
        before_model_callback=agent_before_model_guardrail,
        before_tool_callback=agent_before_tool_guardrail,
        on_tool_error_callback=agent_on_tool_error_callback,
    )


def create_order_action_agent(settings: Settings) -> LlmAgent:
    """Create the high-reasoning specialist executing order lookups, refunds, and escalations."""
    return LlmAgent(
        name="order_action_agent",
        model=_build_gemini_model(settings.reasoning_model),
        description=(
            "Resolves NordicPeak customer order inquiries, checks order status, processes "
            "policy-eligible refunds (with HITL confirmation >= $50 and $500 hard cap), "
            "handles HITL-confirmed cancellations, and creates escalation tickets."
        ),
        instruction=ORDER_ACTION_INSTRUCTION,
        tools=build_order_tools(settings),
        output_key="order_resolution_draft",
        generate_content_config=_build_generate_config(temperature=0.1),
        before_model_callback=agent_before_model_guardrail,
        before_tool_callback=agent_before_tool_guardrail,
        on_tool_error_callback=agent_on_tool_error_callback,
    )


def create_policy_compliance_critic(settings: Settings) -> LlmAgent:
    """Create the dedicated non-tool compliance critic using strict ``output_schema``.

    Uses ``include_contents='none'`` so it receives only focused state handoff
    (``{order_resolution_draft?}`` and ``{customer_tier?}``), avoiding context bloat.
    """
    return LlmAgent(
        name="policy_compliance_critic",
        model=_build_gemini_model(settings.fast_model),
        description=(
            "Audits the proposed order resolution draft for NordicPeak policy compliance, "
            "refund caps, HITL confirmation integrity, and PII hygiene before returning "
            "a strictly structured ComplianceAuditResult."
        ),
        instruction=POLICY_COMPLIANCE_CRITIC_INSTRUCTION,
        tools=[],  # Kept strictly tool-free for ADK output_schema compatibility
        include_contents="none",
        output_schema=ComplianceAuditResult,
        output_key="compliance_audit_result",
        generate_content_config=_build_generate_config(temperature=0.0),
        before_model_callback=agent_before_model_guardrail,
    )


def create_order_resolution_pipeline(settings: Settings) -> SequentialAgent:
    """Create the two-stage SequentialAgent: action specialist -> compliance critic."""
    return SequentialAgent(
        name="order_resolution_pipeline",
        description=(
            "Handles all customer order status checks, refund requests, order cancellations, "
            "damaged gear order claims, and escalation tickets, followed by mandatory "
            "policy compliance auditing before replying to the customer."
        ),
        sub_agents=[
            create_order_action_agent(settings),
            create_policy_compliance_critic(settings),
        ],
    )


def create_root_agent(settings: Settings | None = None) -> LlmAgent:
    """Create the root coordinator routing between knowledge and order specialists."""
    cfg = settings or get_settings()
    return LlmAgent(
        name="cs_triage_coordinator",
        model=_build_gemini_model(cfg.fast_model),
        description=(
            "Primary Customer Support Triage Coordinator for NordicPeak Outdoor Gear. "
            "Routes knowledge/FAQ/document-upload requests to knowledge_research_agent "
            "and order/refund/cancellation/escalation requests to order_resolution_pipeline."
        ),
        instruction=COORDINATOR_INSTRUCTION,
        sub_agents=[
            create_knowledge_research_agent(cfg),
            create_order_resolution_pipeline(cfg),
        ],
        generate_content_config=_build_generate_config(temperature=0.2),
        before_agent_callback=initialize_session_state_callback,
        after_agent_callback=schedule_memory_consolidation_callback,
        before_model_callback=agent_before_model_guardrail,
        before_tool_callback=agent_before_tool_guardrail,
        on_tool_error_callback=agent_on_tool_error_callback,
    )


def build_app(settings: Settings | None = None) -> App:
    """Assemble the top-level ADK App with compaction, caching, resumability, and plugins."""
    cfg = settings or get_settings()
    configure_logging(cfg)

    coordinator = create_root_agent(cfg)
    compaction_config = EventsCompactionConfig(
        compaction_interval=cfg.compaction_interval,
        overlap_size=cfg.compaction_overlap_size,
        summarizer=LlmEventSummarizer(llm=_build_gemini_model(cfg.fast_model)),
    )
    context_cache = (
        ContextCacheConfig(
            min_tokens=cfg.context_cache_min_tokens,
            ttl_seconds=cfg.context_cache_ttl_seconds,
            cache_intervals=cfg.context_cache_intervals,
        )
        if cfg.enable_context_cache
        else None
    )

    plugins = [
        LoggingPlugin(name="adk_structured_logging"),
        ReflectAndRetryToolPlugin(
            name="tool_reflect_and_retry",
            max_retries=2,
            throw_exception_if_retry_exceeded=False,
        ),
        PolicyGuardrailPlugin(
            name="nordicpeak_policy_guardrail",
            settings=cfg,
            pii_redactor=get_pii_redactor(cfg),
        ),
    ]

    return App(
        name=cfg.app_name,
        root_agent=coordinator,
        plugins=plugins,
        events_compaction_config=compaction_config,
        context_cache_config=context_cache,
        resumability_config=ResumabilityConfig(is_resumable=True),
    )


# Module-level singletons discovered by `adk web`, `adk eval`, and `AgentEvaluator`
app: App = build_app()
root_agent: LlmAgent = app.root_agent  # type: ignore[assignment]
