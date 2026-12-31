"""Distributed tracing with OpenTelemetry and lazy Google Cloud Trace export.

Exports spans to Google Cloud Trace via ``CloudTraceSpanExporter`` when
``ENABLE_CLOUD_TRACE=true``, to an OTLP endpoint when
``OTEL_EXPORTER_OTLP_ENDPOINT`` is set, or locally (console / in-process).
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import (
    BatchSpanProcessor,
    ConsoleSpanExporter,
    SimpleSpanProcessor,
    SpanExporter,
)
from opentelemetry.trace import Status, StatusCode, Tracer

from cs_agent.config import Settings, get_settings
from cs_agent.security.pii_redactor import get_pii_redactor

logger = logging.getLogger(__name__)

_TRACER_PROVIDER: TracerProvider | None = None


def configure_tracing(
    settings: Settings | None = None,
    exporter: SpanExporter | None = None,
    force: bool = False,
) -> TracerProvider:
    """Initialize and return an OpenTelemetry TracerProvider.

    Lazy-loads ``CloudTraceSpanExporter`` only when ``ENABLE_CLOUD_TRACE=true``.
    Accepts a custom ``exporter`` (e.g., ``InMemorySpanExporter`` in unit tests).
    """
    global _TRACER_PROVIDER
    if _TRACER_PROVIDER is not None and not force:
        return _TRACER_PROVIDER

    cfg = settings or get_settings()
    resource = Resource.create(
        {
            "service.name": cfg.service_name,
            "service.version": "1.0.0",
            "deployment.environment": cfg.environment,
        }
    )
    provider = TracerProvider(resource=resource)

    if exporter is not None:
        provider.add_span_processor(SimpleSpanProcessor(exporter))
    elif cfg.enable_cloud_trace:
        try:
            from opentelemetry.exporter.cloud_trace import CloudTraceSpanExporter

            cloud_exporter = CloudTraceSpanExporter(project_id=cfg.gcp_project)
            provider.add_span_processor(BatchSpanProcessor(cloud_exporter))
        except Exception as exc:
            logger.warning(
                "Cloud Trace exporter initialization failed; using local span processor.",
                extra={"event": "cloud_trace_fallback", "details": {"error": type(exc).__name__}},
            )
            if cfg.otel_console_export:
                provider.add_span_processor(SimpleSpanProcessor(ConsoleSpanExporter()))
    elif cfg.otel_exporter_otlp_endpoint:
        try:
            from opentelemetry.exporter.otlp.proto.http.trace_exporter import (
                OTLPSpanExporter,
            )

            otlp_exporter = OTLPSpanExporter(endpoint=cfg.otel_exporter_otlp_endpoint)
            provider.add_span_processor(BatchSpanProcessor(otlp_exporter))
        except Exception as exc:
            logger.warning(
                "OTLP exporter initialization failed; tracing stays local.",
                extra={"event": "otlp_trace_fallback", "details": {"error": type(exc).__name__}},
            )
    elif cfg.otel_console_export:
        provider.add_span_processor(SimpleSpanProcessor(ConsoleSpanExporter()))

    _TRACER_PROVIDER = provider
    # Set globally if not already replaced; also always expose via get_tracer().
    try:
        trace.set_tracer_provider(provider)
    except Exception:
        pass
    return provider


def get_tracer(name: str = "nordicpeak.cs_agent") -> Tracer:
    """Return an OpenTelemetry Tracer bound to the configured provider."""
    provider = _TRACER_PROVIDER or configure_tracing()
    return provider.get_tracer(name)


def _sanitize_span_value(value: Any) -> str | bool | int | float:
    redactor = get_pii_redactor()
    if isinstance(value, bool | int | float):
        return value
    return redactor.redact_text(str(value))


@contextmanager
def trace_span(
    span_name: str,
    attributes: dict[str, Any] | None = None,
) -> Iterator[trace.Span]:
    """Context manager creating a custom OpenTelemetry span with PII-safe attributes."""
    tracer = get_tracer()
    with tracer.start_as_current_span(span_name) as span:
        if attributes:
            for key, val in attributes.items():
                if val is not None:
                    span.set_attribute(key, _sanitize_span_value(val))
        try:
            yield span
        except Exception as exc:
            span.record_exception(exc)
            span.set_status(Status(StatusCode.ERROR, str(exc)))
            raise
