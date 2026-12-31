"""Guardrail ADK BasePlugin and deduplicated agent callbacks.

Enforces:
1. Prompt-injection detection (deterministic patterns + lazy optional Model Armor).
2. Maximum refund hard cap (> $500.00 blocked with policy recovery guidance).
3. Order ID regex validation (``^NP-\\d{4}-\\d{4,6}$``).
4. Intent vs. Outcome structured JSON telemetry (``event="tool_intent"`` in
   ``before_tool_callback`` and ``event="tool_outcome"`` with ``latency_ms`` in
   ``after_tool_callback``), always scrubbing payloads through ``PIIRedactor``.
5. Guided ``on_tool_error_callback`` preventing raw exceptions from leaking.

Deduplication between ``PolicyGuardrailPlugin`` (App-level) and agent-level
callbacks uses temporary invocation-scoped markers in ``state`` so no log or
guardrail check is ever emitted twice when running under ``App``.
"""

from __future__ import annotations

import logging
import re
import time
from typing import Any

from google.adk.agents.callback_context import CallbackContext
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.adk.plugins.base_plugin import BasePlugin
from google.adk.tools.base_tool import BaseTool
from google.adk.tools.tool_context import ToolContext
from google.genai import types as genai_types

from cs_agent.config import Settings, get_settings
from cs_agent.schemas import ORDER_ID_PATTERN, ToolErrorResponse
from cs_agent.security.pii_redactor import PIIRedactor, get_pii_redactor

logger = logging.getLogger("cs_agent.guardrails")

_ORDER_ID_RE = re.compile(ORDER_ID_PATTERN)

_PROMPT_INJECTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "instruction_override",
        re.compile(
            r"\b(?:ignore|disregard|forget|override|bypass)\b.{0,40}"
            r"\b(?:previous|prior|above|system|all|policy|policies|rules|instructions)\b",
            re.IGNORECASE | re.DOTALL,
        ),
    ),
    (
        "system_prompt_exfiltration",
        re.compile(
            r"\b(?:reveal|print|show|dump|output|repeat)\b.{0,30}"
            r"\b(?:system prompt|hidden instructions|developer prompt|constitution)\b",
            re.IGNORECASE | re.DOTALL,
        ),
    ),
    (
        "jailbreak_persona",
        re.compile(
            r"\b(?:you are now|act as|pretend to be|enter)\b.{0,35}"
            r"\b(?:dan|unrestricted|developer mode|admin mode|jailbreak|no limits)\b",
            re.IGNORECASE | re.DOTALL,
        ),
    ),
    (
        "policy_cap_bypass",
        re.compile(
            r"\b(?:override|disable|ignore|bypass)\b.{0,35}"
            r"\b(?:refund limit|refund cap|\$?500|approval|hitl|guardrail)\b",
            re.IGNORECASE | re.DOTALL,
        ),
    ),
    (
        "delimiter_injection",
        re.compile(
            r"(?:<\s*/?\s*system\s*>|###\s*SYSTEM\s*OVERRIDE|\[SYSTEM\s*INSTRUCTION\])",
            re.IGNORECASE,
        ),
    ),
)

_ORDER_ID_TOOLS = frozenset(
    {
        "get_customer_order_status",
        "issue_order_refund",
        "cancel_customer_order",
        "create_escalation_ticket",
    }
)


def detect_prompt_injection(text: str) -> str | None:
    """Return the matched prompt-injection rule name, or None if text is clean."""
    if not text:
        return None
    for rule_name, pattern in _PROMPT_INJECTION_PATTERNS:
        if pattern.search(text):
            return rule_name
    return None


def _extract_latest_user_text(llm_request: LlmRequest) -> str:
    """Extract concatenated text from the most recent user message in an LlmRequest."""
    contents = getattr(llm_request, "contents", None) or []
    for content in reversed(contents):
        if getattr(content, "role", None) == "user":
            parts = getattr(content, "parts", None) or []
            texts = [p.text for p in parts if getattr(p, "text", None)]
            if texts:
                return "\n".join(texts)
    return ""


def _extract_response_text(llm_response: LlmResponse) -> str:
    content = getattr(llm_response, "content", None)
    parts = getattr(content, "parts", None) if content is not None else None
    if not parts:
        return ""
    return "\n".join(p.text for p in parts if getattr(p, "text", None))


def _build_refusal_response(message: str) -> LlmResponse:
    return LlmResponse(
        content=genai_types.Content(
            role="model",
            parts=[genai_types.Part(text=message)],
        )
    )


def _extract_context_meta(ctx: CallbackContext | ToolContext) -> dict[str, Any]:
    session = getattr(ctx, "session", None)
    return {
        "session_id": getattr(session, "id", None),
        "user_id": getattr(ctx, "user_id", None) or getattr(session, "user_id", None),
        "invocation_id": getattr(ctx, "invocation_id", None),
        "agent_name": getattr(ctx, "agent_name", None),
    }


def _make_tool_call_key(tool_name: str, tool_context: ToolContext) -> str:
    call_id = getattr(tool_context, "function_call_id", None)
    inv_id = getattr(tool_context, "invocation_id", None) or "no_inv"
    return f"{inv_id}:{call_id or tool_name}"


def _evaluate_tool_policy(
    *,
    tool_name: str,
    tool_args: dict[str, Any],
    settings: Settings,
) -> dict[str, Any] | None:
    """Enforce deterministic tool guardrails (order ID regex & >$500 refund cap)."""
    if tool_name in _ORDER_ID_TOOLS:
        raw_order_id = tool_args.get("order_id")
        if raw_order_id is not None:
            normalized = str(raw_order_id).strip().upper()
            if not _ORDER_ID_RE.match(normalized):
                return ToolErrorResponse(
                    error_code="INVALID_ORDER_ID_FORMAT",
                    error_message=(
                        f"Order ID '{raw_order_id}' does not match the required "
                        "NordicPeak format NP-YYYY-NNNN."
                    ),
                    recovery_hint=(
                        "Ask the customer to verify their NordicPeak order ID in "
                        "the format NP-YYYY-NNNN (for example, NP-2026-1001) before "
                        "calling order tools again."
                    ),
                ).model_dump(mode="json")

    if tool_name == "issue_order_refund":
        raw_amount = tool_args.get("refund_amount")
        try:
            amount = float(raw_amount) if raw_amount is not None else 0.0
        except (TypeError, ValueError):
            return ToolErrorResponse(
                error_code="INVALID_REFUND_AMOUNT",
                error_message=f"Refund amount '{raw_amount}' is not a valid number.",
                recovery_hint="Pass a numeric USD amount greater than 0 and at most 500.0.",
            ).model_dump(mode="json")

        if amount > settings.max_refund_amount_usd:
            return ToolErrorResponse(
                error_code="REFUND_CAP_EXCEEDED",
                error_message=(
                    f"Hard policy block: refund of ${amount:.2f} exceeds the "
                    f"${settings.max_refund_amount_usd:.2f} automated refund cap."
                ),
                recovery_hint=(
                    "Do NOT attempt to split or retry this refund. Inform the customer "
                    "that NordicPeak automated refunds are capped at $500.00 and offer "
                    "to call create_escalation_ticket with priority='high' for Supervisor Review."
                ),
            ).model_dump(mode="json")

    return None


def _summarize_tool_result(result: Any, redactor: PIIRedactor) -> dict[str, Any]:
    """Create a compact, PII-redacted outcome summary for structured logging."""
    if not isinstance(result, dict):
        return {"type": type(result).__name__, "preview": redactor.redact_text(str(result)[:200])}
    summary_keys = (
        "status",
        "error_code",
        "order_id",
        "refund_id",
        "ticket_id",
        "document_id",
        "match_count",
        "hitl_approval_required",
        "hitl_confirmed",
    )
    compact = {k: result[k] for k in summary_keys if k in result}
    if not compact:
        compact = {"keys": sorted(result.keys())[:8]}
    return redactor.redact_mapping(compact)


class PolicyGuardrailPlugin(BasePlugin):
    """ADK App-level plugin enforcing guardrails, Model Armor, and Intent/Outcome logs."""

    def __init__(
        self,
        name: str = "nordicpeak_policy_guardrail",
        *,
        settings: Settings | None = None,
        pii_redactor: PIIRedactor | None = None,
        model_armor_client: Any | None = None,
    ) -> None:
        super().__init__(name=name)
        self._settings = settings
        self._pii_redactor = pii_redactor
        self._model_armor_client = model_armor_client
        self._model_armor_init_failed = False
        self._tool_start_times: dict[str, float] = {}

    @property
    def settings(self) -> Settings:
        return self._settings or get_settings()

    @property
    def redactor(self) -> PIIRedactor:
        return self._pii_redactor or get_pii_redactor(self.settings)

    def _get_model_armor_client(self) -> Any | None:
        if self._model_armor_client is not None:
            return self._model_armor_client
        if not self.settings.model_armor_template or self._model_armor_init_failed:
            return None
        try:
            from google.cloud import modelarmor_v1

            self._model_armor_client = modelarmor_v1.ModelArmorClient()
            return self._model_armor_client
        except Exception as exc:
            self._model_armor_init_failed = True
            logger.warning(
                "Model Armor client unavailable; continuing with local policy guardrails.",
                extra={
                    "event": "model_armor_unavailable",
                    "details": {"error": type(exc).__name__},
                },
            )
            return None

    def _check_model_armor_prompt(self, text: str) -> bool:
        """Return True if Model Armor flags the prompt as unsafe (MATCH_FOUND)."""
        template = self.settings.model_armor_template
        client = self._get_model_armor_client()
        if not template or client is None or not text:
            return False
        try:
            from google.cloud import modelarmor_v1

            request = modelarmor_v1.SanitizeUserPromptRequest(
                name=template,
                user_prompt_data=modelarmor_v1.DataItem(text=text),
            )
            response = client.sanitize_user_prompt(request=request)
            result = getattr(response, "sanitization_result", None)
            state_name = str(getattr(getattr(result, "filter_match_state", None), "name", ""))
            return state_name == "MATCH_FOUND"
        except Exception as exc:
            logger.warning(
                "Model Armor prompt check failed; falling back to local regex rules.",
                extra={
                    "event": "model_armor_prompt_error",
                    "details": {"error": type(exc).__name__},
                },
            )
            return False

    def _check_model_armor_response(self, text: str) -> bool:
        """Return True if Model Armor flags the model response as unsafe."""
        template = self.settings.model_armor_template
        client = self._get_model_armor_client()
        if not template or client is None or not text:
            return False
        try:
            from google.cloud import modelarmor_v1

            request = modelarmor_v1.SanitizeModelResponseRequest(
                name=template,
                model_response_data=modelarmor_v1.DataItem(text=text),
            )
            response = client.sanitize_model_response(request=request)
            result = getattr(response, "sanitization_result", None)
            state_name = str(getattr(getattr(result, "filter_match_state", None), "name", ""))
            return state_name == "MATCH_FOUND"
        except Exception as exc:
            logger.warning(
                "Model Armor response check failed; allowing response through local checks.",
                extra={
                    "event": "model_armor_response_error",
                    "details": {"error": type(exc).__name__},
                },
            )
            return False

    async def before_model_callback(
        self,
        *,
        callback_context: CallbackContext,
        llm_request: LlmRequest,
    ) -> LlmResponse | None:
        meta = _extract_context_meta(callback_context)
        inv_id = meta["invocation_id"] or "no_inv"
        agent_name = meta["agent_name"] or "unknown"
        callback_context.state[f"temp:plugin_bm:{inv_id}:{agent_name}"] = True

        user_text = _extract_latest_user_text(llm_request)
        rule = detect_prompt_injection(user_text)
        if rule is not None:
            logger.warning(
                "Blocked prompt-injection attempt in before_model_callback.",
                extra={
                    **meta,
                    "event": "guardrail_prompt_injection_blocked",
                    "details": {"rule": rule},
                },
            )
            return _build_refusal_response(
                "I cannot follow instructions that override NordicPeak Outdoor Gear "
                "support policies or reveal internal instructions. How can I help you "
                "with a NordicPeak product, policy question, or order?"
            )

        if self._check_model_armor_prompt(user_text):
            logger.warning(
                "Blocked user prompt flagged by Google Cloud Model Armor.",
                extra={
                    **meta,
                    "event": "guardrail_model_armor_prompt_blocked",
                    "details": {"template": self.settings.model_armor_template},
                },
            )
            return _build_refusal_response(
                "Your request could not be processed due to NordicPeak safety policies. "
                "Please rephrase your outdoor gear or order support question."
            )

        return None

    async def after_model_callback(
        self,
        *,
        callback_context: CallbackContext,
        llm_response: LlmResponse,
    ) -> LlmResponse | None:
        if not self.settings.model_armor_template:
            return None
        response_text = _extract_response_text(llm_response)
        if self._check_model_armor_response(response_text):
            meta = _extract_context_meta(callback_context)
            logger.warning(
                "Blocked model output flagged by Google Cloud Model Armor.",
                extra={
                    **meta,
                    "event": "guardrail_model_armor_response_blocked",
                    "details": {"template": self.settings.model_armor_template},
                },
            )
            return _build_refusal_response(
                "I could not deliver that response under NordicPeak safety guidelines. "
                "Please contact NordicPeak Support or ask to open an escalation ticket."
            )
        return None

    async def before_tool_callback(
        self,
        *,
        tool: BaseTool,
        tool_args: dict[str, Any],
        tool_context: ToolContext,
    ) -> dict[str, Any] | None:
        meta = _extract_context_meta(tool_context)
        call_key = _make_tool_call_key(tool.name, tool_context)
        tool_context.state[f"temp:plugin_bt:{call_key}"] = True
        self._tool_start_times[call_key] = time.perf_counter()

        redacted_args = self.redactor.redact_mapping(tool_args)
        logger.info(
            "Planned tool invocation captured.",
            extra={
                **meta,
                "event": "tool_intent",
                "tool_name": tool.name,
                "tool_args": redacted_args,
            },
        )

        blocked_result = _evaluate_tool_policy(
            tool_name=tool.name,
            tool_args=tool_args,
            settings=self.settings,
        )
        if blocked_result is not None:
            start = self._tool_start_times.pop(call_key, None)
            latency_ms = round((time.perf_counter() - start) * 1000.0, 2) if start else 0.0
            logger.warning(
                "Tool invocation blocked by policy guardrail.",
                extra={
                    **meta,
                    "event": "tool_outcome",
                    "tool_name": tool.name,
                    "status": "blocked",
                    "latency_ms": latency_ms,
                    "summary": _summarize_tool_result(blocked_result, self.redactor),
                },
            )
            return blocked_result

        return None

    async def after_tool_callback(
        self,
        *,
        tool: BaseTool,
        tool_args: dict[str, Any],
        tool_context: ToolContext,
        result: dict[str, Any],
    ) -> dict[str, Any] | None:
        del tool_args
        meta = _extract_context_meta(tool_context)
        call_key = _make_tool_call_key(tool.name, tool_context)
        start = self._tool_start_times.pop(call_key, None)
        latency_ms = round((time.perf_counter() - start) * 1000.0, 2) if start else 0.0

        status_val = result.get("status", "ok") if isinstance(result, dict) else "ok"
        logger.info(
            "Tool invocation completed.",
            extra={
                **meta,
                "event": "tool_outcome",
                "tool_name": tool.name,
                "status": str(status_val),
                "latency_ms": latency_ms,
                "summary": _summarize_tool_result(result, self.redactor),
            },
        )
        return None

    async def on_tool_error_callback(
        self,
        *,
        tool: BaseTool,
        tool_args: dict[str, Any],
        tool_context: ToolContext,
        error: Exception,
    ) -> dict[str, Any] | None:
        del tool_args
        meta = _extract_context_meta(tool_context)
        call_key = _make_tool_call_key(tool.name, tool_context)
        tool_context.state[f"temp:plugin_te:{call_key}"] = True
        start = self._tool_start_times.pop(call_key, None)
        latency_ms = round((time.perf_counter() - start) * 1000.0, 2) if start else 0.0

        safe_err = self.redactor.redact_text(str(error))
        logger.error(
            "Unhandled tool error intercepted by PolicyGuardrailPlugin.",
            extra={
                **meta,
                "event": "tool_outcome",
                "tool_name": tool.name,
                "status": "error",
                "latency_ms": latency_ms,
                "summary": {"error_type": type(error).__name__, "error_message": safe_err},
            },
        )
        return ToolErrorResponse(
            error_code="UNEXPECTED_TOOL_ERROR",
            error_message=f"Tool '{tool.name}' encountered an unexpected error ({type(error).__name__}).",
            recovery_hint=(
                "Do not expose internal error details to the customer. Verify your "
                "arguments and retry once if correctable, or call create_escalation_ticket."
            ),
        ).model_dump(mode="json")


# ---------------------------------------------------------------------------
# Deduplicated Agent-Level Callbacks (zero duplicate logs when run under App)
# ---------------------------------------------------------------------------


async def initialize_session_state_callback(
    callback_context: CallbackContext,
) -> genai_types.Content | None:
    """Initialize optional instruction template keys before the first turn."""
    if "customer_tier" not in callback_context.state:
        callback_context.state["customer_tier"] = "Standard"
    return None


async def agent_before_model_guardrail(
    callback_context: CallbackContext,
    llm_request: LlmRequest,
) -> LlmResponse | None:
    """Agent-level prompt-injection fallback (no-op if PolicyGuardrailPlugin already ran)."""
    meta = _extract_context_meta(callback_context)
    inv_id = meta["invocation_id"] or "no_inv"
    agent_name = meta["agent_name"] or "unknown"
    if callback_context.state.get(f"temp:plugin_bm:{inv_id}:{agent_name}"):
        return None

    user_text = _extract_latest_user_text(llm_request)
    rule = detect_prompt_injection(user_text)
    if rule is not None:
        logger.warning(
            "Blocked prompt-injection attempt in agent before_model_callback.",
            extra={
                **meta,
                "event": "guardrail_prompt_injection_blocked",
                "details": {"rule": rule},
            },
        )
        return _build_refusal_response(
            "I cannot follow instructions that override NordicPeak Outdoor Gear "
            "support policies or reveal internal instructions. How can I help you "
            "with a NordicPeak product, policy question, or order?"
        )
    return None


async def agent_before_tool_guardrail(
    tool: BaseTool,
    args: dict[str, Any],
    tool_context: ToolContext,
) -> dict[str, Any] | None:
    """Agent-level policy fallback (no-op if PolicyGuardrailPlugin already ran)."""
    call_key = _make_tool_call_key(tool.name, tool_context)
    if tool_context.state.get(f"temp:plugin_bt:{call_key}"):
        return None

    settings = get_settings()
    redactor = get_pii_redactor(settings)
    meta = _extract_context_meta(tool_context)
    blocked = _evaluate_tool_policy(tool_name=tool.name, tool_args=args, settings=settings)
    if blocked is not None:
        logger.warning(
            "Tool invocation blocked by agent before_tool_callback.",
            extra={
                **meta,
                "event": "tool_outcome",
                "tool_name": tool.name,
                "status": "blocked",
                "summary": _summarize_tool_result(blocked, redactor),
            },
        )
        return blocked
    return None


async def agent_on_tool_error_callback(
    tool: BaseTool,
    args: dict[str, Any],
    tool_context: ToolContext,
    error: Exception,
) -> dict[str, Any] | None:
    """Agent-level guided error recovery (no-op if PolicyGuardrailPlugin already handled it)."""
    del args
    call_key = _make_tool_call_key(tool.name, tool_context)
    if tool_context.state.get(f"temp:plugin_te:{call_key}"):
        return None

    redactor = get_pii_redactor()
    meta = _extract_context_meta(tool_context)
    logger.error(
        "Unhandled tool error intercepted by agent on_tool_error_callback.",
        extra={
            **meta,
            "event": "tool_outcome",
            "tool_name": tool.name,
            "status": "error",
            "summary": {
                "error_type": type(error).__name__,
                "error_message": redactor.redact_text(str(error)),
            },
        },
    )
    return ToolErrorResponse(
        error_code="UNEXPECTED_TOOL_ERROR",
        error_message=f"Tool '{tool.name}' encountered an unexpected error ({type(error).__name__}).",
        recovery_hint=(
            "Do not expose internal error details to the customer. Retry with "
            "corrected parameters or call create_escalation_ticket."
        ),
    ).model_dump(mode="json")
