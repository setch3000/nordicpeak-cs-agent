"""Unit tests for JSON logging, zero print() enforcement, OTel spans, and secrets."""

from __future__ import annotations

import ast
import json
import logging
from types import SimpleNamespace
from typing import Any

import pytest
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from cs_agent.config import REPO_ROOT, Settings
from cs_agent.observability.logging_config import PIIRedactionFilter, StructuredJsonFormatter
from cs_agent.observability.tracing import configure_tracing
from cs_agent.security.secrets import SecretProvider
from cs_agent.tools.knowledge_tools import search_knowledge_base
from cs_agent.tools.order_tools import get_customer_order_status


def test_zero_print_calls_in_cs_agent_package() -> None:
    """Hard check: zero print() calls anywhere in cs_agent/."""
    package_root = REPO_ROOT / "cs_agent"
    offenders: list[str] = []
    for py_file in sorted(package_root.rglob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=py_file.as_posix())
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "print"
            ):
                offenders.append(f"{py_file.relative_to(REPO_ROOT)}:{node.lineno}")
    assert offenders == [], f"Found forbidden print() calls in cs_agent/: {offenders}"


def test_structured_json_formatter_emits_required_fields_and_redacts_pii() -> None:
    formatter = StructuredJsonFormatter()
    pii_filter = PIIRedactionFilter()
    record = logging.LogRecord(
        name="cs_agent.test",
        level=logging.INFO,
        pathname=__file__,
        lineno=42,
        msg="Handled inquiry for user@example.test",
        args=(),
        exc_info=None,
    )
    record.event = "tool_outcome"
    record.session_id = "sess-42"
    record.user_id = "user-42"
    record.invocation_id = "inv-42"
    record.agent_name = "order_action_agent"
    record.tool_name = "get_customer_order_status"
    record.latency_ms = 12.34

    assert pii_filter.filter(record) is True
    parsed = json.loads(formatter.format(record))
    assert parsed["severity"] == "INFO"
    assert parsed["event"] == "tool_outcome"
    assert parsed["session_id"] == "sess-42"
    assert parsed["user_id"] == "user-42"
    assert parsed["invocation_id"] == "inv-42"
    assert parsed["agent_name"] == "order_action_agent"
    assert parsed["tool_name"] == "get_customer_order_status"
    assert parsed["latency_ms"] == 12.34
    assert "[REDACTED_EMAIL]" in parsed["message"]
    assert "user@example.test" not in parsed["message"]


def test_opentelemetry_custom_spans_wrap_knowledge_and_order_tools() -> None:
    exporter = InMemorySpanExporter()
    configure_tracing(settings=Settings(), exporter=exporter, force=True)

    search_knowledge_base("Alpine Lifetime Warranty")
    get_customer_order_status("NP-2026-1001")

    span_names = [span.name for span in exporter.get_finished_spans()]
    assert "nordicpeak.tool.search_knowledge_base" in span_names
    assert "nordicpeak.tool.get_customer_order_status" in span_names


def test_secret_provider_secret_manager_and_env_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Local env-var fallback when Secret Manager is disabled
    monkeypatch.setenv("DEMO_LOCAL_SECRET", "local-placeholder-val")
    local_provider = SecretProvider(project_id=None, use_secret_manager=False)
    assert local_provider.get_secret("demo-secret", env_var="DEMO_LOCAL_SECRET") == "local-placeholder-val"

    # 2. Mocked Secret Manager client path
    accessed: list[str] = []

    class _FakeSecretClient:
        def access_secret_version(self, *, request: dict[str, Any]) -> Any:
            accessed.append(request["name"])
            return SimpleNamespace(payload=SimpleNamespace(data=b"sm-resolved-value\n"))

    sm_provider = SecretProvider(
        project_id="nordicpeak-demo",
        use_secret_manager=True,
        client=_FakeSecretClient(),
    )
    assert sm_provider.get_secret("gemini-api-key") == "sm-resolved-value"
    # Second call uses cache
    assert sm_provider.get_secret("gemini-api-key") == "sm-resolved-value"
    assert accessed == ["projects/nordicpeak-demo/secrets/gemini-api-key/versions/latest"]
