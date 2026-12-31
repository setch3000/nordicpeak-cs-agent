"""Deploy NordicPeak Outdoor Gear CS multi-agent App to Vertex AI Agent Engine.

Configures:
- ``enable_tracing=True`` on ``AdkApp`` alongside Agent Engine OTel telemetry
  environment variables (``GOOGLE_CLOUD_AGENT_ENGINE_ENABLE_TELEMETRY=true``).
- Managed ``VertexAiSessionService`` and ``VertexAiMemoryBankService`` runtime flags.
- Cloud Logging, Cloud Trace, Cloud DLP, and Secret Manager production flags.

Supports ``--dry-run`` to inspect the exact deployment payload without making
GCP API calls.
"""

from __future__ import annotations

import argparse
import inspect
import json
import logging
import os
import sys
from typing import Any

from cs_agent.agent import app as cs_adk_app
from cs_agent.config import get_settings
from cs_agent.observability.logging_config import configure_logging

logger = logging.getLogger("cs_agent.deploy")


def build_deployment_env_vars() -> dict[str, str]:
    """Build non-secret production environment variables for Vertex AI Agent Engine."""
    settings = get_settings()
    env_vars: dict[str, str] = {
        "ENVIRONMENT": os.environ.get("ENVIRONMENT", "production"),
        "GOOGLE_GENAI_USE_VERTEXAI": "TRUE",
        "FAST_MODEL": settings.fast_model,
        "REASONING_MODEL": settings.reasoning_model,
        "ENABLE_CLOUD_LOGGING": "true",
        "ENABLE_CLOUD_TRACE": "true",
        "USE_CLOUD_DLP": "true",
        "USE_SECRET_MANAGER": "true",
        "GOOGLE_CLOUD_AGENT_ENGINE_ENABLE_TELEMETRY": "true",
        "OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT": "NO_CONTENT",
        "ADK_CAPTURE_MESSAGE_CONTENT_IN_SPANS": "false",
    }
    if settings.vertex_search_datastore_id:
        env_vars["VERTEX_SEARCH_DATASTORE_ID"] = settings.vertex_search_datastore_id
    if settings.model_armor_template:
        env_vars["MODEL_ARMOR_TEMPLATE"] = settings.model_armor_template
    return env_vars


def build_requirements_list() -> list[str]:
    """Return pinned runtime dependencies required inside Agent Engine."""
    return [
        "google-adk[db,gcp,otel-gcp]>=2.14.0,<3.0.0",
        "google-cloud-aiplatform[adk,agent_engines]>=1.100.0",
        "pydantic>=2.10.0,<3.0.0",
        "pydantic-settings>=2.7.0,<3.0.0",
        "sqlalchemy[asyncio]>=2.0.35,<3.0.0",
        "aiosqlite>=0.20.0,<1.0.0",
        "asyncpg>=0.30.0,<1.0.0",
        "google-cloud-logging>=3.11.0,<4.0.0",
        "google-cloud-dlp>=3.25.0,<4.0.0",
        "google-cloud-secret-manager>=2.21.0,<3.0.0",
        "google-cloud-modelarmor>=0.2.0,<1.0.0",
        "opentelemetry-sdk>=1.28.0,<2.0.0",
        "opentelemetry-exporter-gcp-trace>=1.9.0,<2.0.0",
    ]


def build_adk_app_kwargs(adk_app_cls: type[Any]) -> dict[str, Any]:
    """Build compatible kwargs for ``vertexai.agent_engines.AdkApp`` with tracing enabled."""
    params = inspect.signature(adk_app_cls.__init__).parameters
    kwargs: dict[str, Any] = {}
    if "app" in params:
        kwargs["app"] = cs_adk_app
    else:
        kwargs["agent"] = cs_adk_app.root_agent
    if "enable_tracing" in params:
        kwargs["enable_tracing"] = True
    return kwargs


def deploy(
    *,
    project: str,
    location: str,
    staging_bucket: str,
    display_name: str,
    service_account: str | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Deploy the NordicPeak CS multi-agent app to Vertex AI Agent Engine."""
    env_vars = build_deployment_env_vars()
    requirements = build_requirements_list()

    plan: dict[str, Any] = {
        "project": project,
        "location": location,
        "staging_bucket": staging_bucket,
        "display_name": display_name,
        "app_name": cs_adk_app.name,
        "enable_tracing": True,
        "service_account": service_account,
        "env_vars": env_vars,
        "requirements": requirements,
    }

    if dry_run:
        logger.info(
            "Dry-run Agent Engine deployment plan constructed.",
            extra={"event": "agent_engine_deploy_dry_run", "details": plan},
        )
        return plan

    import vertexai
    from vertexai import agent_engines

    vertexai.init(
        project=project,
        location=location,
        staging_bucket=staging_bucket,
    )

    adk_app_kwargs = build_adk_app_kwargs(agent_engines.AdkApp)
    adk_app_kwargs.setdefault("enable_tracing", True)
    remote_wrapper = agent_engines.AdkApp(**adk_app_kwargs)

    create_kwargs: dict[str, Any] = {
        "agent_engine": remote_wrapper,
        "display_name": display_name,
        "description": (
            "NordicPeak Outdoor Gear multi-agent Customer Support system "
            "(ADK App with guardrails, HITL, PII redaction, and Cloud Trace)."
        ),
        "requirements": requirements,
        "extra_packages": ["cs_agent", "data"],
        "env_vars": env_vars,
    }
    if service_account:
        create_kwargs["service_account"] = service_account

    remote_engine = agent_engines.create(**create_kwargs)
    resource_name = str(getattr(remote_engine, "resource_name", ""))
    logger.info(
        "Vertex AI Agent Engine deployment succeeded.",
        extra={
            "event": "agent_engine_deploy_complete",
            "details": {"resource_name": resource_name, "enable_tracing": True},
        },
    )
    return {"resource_name": resource_name, **plan}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Deploy NordicPeak CS ADK App to Vertex AI Agent Engine."
    )
    parser.add_argument(
        "--project",
        default=os.environ.get("GOOGLE_CLOUD_PROJECT", ""),
        help="GCP project ID (or GOOGLE_CLOUD_PROJECT env var).",
    )
    parser.add_argument(
        "--location",
        default=os.environ.get("GOOGLE_CLOUD_LOCATION", "us-central1"),
        help="Vertex AI region (default: us-central1).",
    )
    parser.add_argument(
        "--staging-bucket",
        default=os.environ.get("AGENT_ENGINE_STAGING_BUCKET", ""),
        help="GCS staging bucket URI (e.g., gs://my-project-agent-engine-staging).",
    )
    parser.add_argument(
        "--display-name",
        default="nordicpeak-cs-agent",
        help="Display name in Vertex AI Agent Engine.",
    )
    parser.add_argument(
        "--service-account",
        default=os.environ.get("RUNTIME_SERVICE_ACCOUNT"),
        help="Optional dedicated least-privilege runtime service account email.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate and emit the deployment plan without calling Vertex AI APIs.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    configure_logging()
    args = parse_args(argv)
    if not args.dry_run and (not args.project or not args.staging_bucket):
        logger.error(
            "Both --project and --staging-bucket are required unless --dry-run is set.",
            extra={"event": "agent_engine_deploy_invalid_args"},
        )
        return 2

    result = deploy(
        project=args.project or "dry-run-project",
        location=args.location,
        staging_bucket=args.staging_bucket or "gs://dry-run-staging-bucket",
        display_name=args.display_name,
        service_account=args.service_account,
        dry_run=args.dry_run,
    )
    sys.stdout.write(json.dumps(result, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
