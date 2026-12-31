"""Structured JSON logging with mandatory PII redaction and lazy Cloud Logging.

Zero ``print()`` statements are used anywhere in the agent runtime. All logs are
formatted as structured JSON with standardized AgentOps correlation fields:
``session_id``, ``user_id``, ``invocation_id``, ``agent_name``, ``tool_name``,
``latency_ms``, ``trace_id``, and ``span_id``.
"""

from __future__ import annotations

import json
import logging
import sys
from datetime import UTC, datetime
from typing import Any

from opentelemetry import trace

from cs_agent.config import Settings, get_settings
from cs_agent.security.pii_redactor import PIIRedactor, get_pii_redactor

_STRUCTURED_FIELDS = (
    "event",
    "session_id",
    "user_id",
    "invocation_id",
    "agent_name",
    "tool_name",
    "status",
    "latency_ms",
    "tool_args",
    "summary",
    "details",
)


class PIIRedactionFilter(logging.Filter):
    """Logging filter that scrubs PII from messages and structured extras before emission."""

    def __init__(self, redactor: PIIRedactor | None = None) -> None:
        super().__init__()
        self._redactor = redactor

    @property
    def redactor(self) -> PIIRedactor:
        if self._redactor is None:
            self._redactor = get_pii_redactor()
        return self._redactor

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, str):
            record.msg = self.redactor.redact_text(record.msg)
        if record.args:
            if isinstance(record.args, dict):
                record.args = self.redactor.redact_mapping(record.args)
            elif isinstance(record.args, tuple):
                record.args = tuple(self.redactor.redact_value(a) for a in record.args)
            else:
                record.args = self.redactor.redact_value(record.args)

        for field_name in _STRUCTURED_FIELDS:
            if hasattr(record, field_name):
                raw_val = getattr(record, field_name)
                setattr(record, field_name, self.redactor.redact_value(raw_val))
        return True


class StructuredJsonFormatter(logging.Formatter):
    """Formats LogRecords as single-line Cloud Logging-compatible JSON."""

    def format(self, record: logging.LogRecord) -> str:
        span = trace.get_current_span()
        span_ctx = span.get_span_context() if span is not None else None
        trace_id = (
            f"{span_ctx.trace_id:032x}"
            if span_ctx is not None and span_ctx.is_valid
            else None
        )
        span_id = (
            f"{span_ctx.span_id:016x}"
            if span_ctx is not None and span_ctx.is_valid
            else None
        )

        payload: dict[str, Any] = {
            "timestamp": datetime.fromtimestamp(record.created, tz=UTC).isoformat(),
            "severity": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "event": getattr(record, "event", "log"),
            "session_id": getattr(record, "session_id", None),
            "user_id": getattr(record, "user_id", None),
            "invocation_id": getattr(record, "invocation_id", None),
            "agent_name": getattr(record, "agent_name", None),
            "tool_name": getattr(record, "tool_name", None),
            "latency_ms": getattr(record, "latency_ms", None),
            "trace_id": trace_id,
            "span_id": span_id,
        }

        tool_args = getattr(record, "tool_args", None)
        if tool_args is not None:
            payload["args"] = tool_args

        for optional_key in ("status", "summary", "details"):
            val = getattr(record, optional_key, None)
            if val is not None:
                payload[optional_key] = val

        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)

        return json.dumps(payload, default=str, ensure_ascii=False)


_LOGGING_CONFIGURED = False


def configure_logging(
    settings: Settings | None = None,
    redactor: PIIRedactor | None = None,
    force: bool = False,
) -> logging.Logger:
    """Configure structured JSON logging for the ``cs_agent`` logger hierarchy.

    When ``ENABLE_CLOUD_LOGGING=true``, lazily attaches Google Cloud Logging's
    structured handler; otherwise emits JSON lines to ``sys.stdout``.
    """
    global _LOGGING_CONFIGURED
    cfg = settings or get_settings()
    target_logger = logging.getLogger("cs_agent")

    if _LOGGING_CONFIGURED and not force:
        return target_logger

    level = getattr(logging, cfg.log_level.upper(), logging.INFO)
    target_logger.setLevel(level)
    target_logger.handlers.clear()
    target_logger.propagate = False

    pii_filter = PIIRedactionFilter(redactor=redactor)
    formatter = StructuredJsonFormatter()

    handler: logging.Handler | None = None
    if cfg.enable_cloud_logging and cfg.gcp_project:
        try:
            from google.cloud import logging as cloud_logging

            client = cloud_logging.Client(project=cfg.gcp_project)
            handler = client.get_default_handler()
            handler.setFormatter(formatter)
        except Exception:
            handler = None

    if handler is None:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(formatter)

    handler.addFilter(pii_filter)
    target_logger.addHandler(handler)
    _LOGGING_CONFIGURED = True
    return target_logger
