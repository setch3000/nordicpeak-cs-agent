"""Secure secret management with Google Cloud Secret Manager and env-var fallback.

The Secret Manager client is initialized lazily only when ``USE_SECRET_MANAGER=true``
and a secret is actually requested, ensuring zero credential errors during import
or offline test execution.
"""

from __future__ import annotations

import logging
import os
from functools import lru_cache
from typing import Any

from cs_agent.config import Settings, get_settings

logger = logging.getLogger(__name__)


class SecretProvider:
    """Reads sensitive configuration from Google Cloud Secret Manager or environment."""

    def __init__(
        self,
        project_id: str | None = None,
        use_secret_manager: bool = False,
        client: Any | None = None,
    ) -> None:
        self._project_id = project_id
        self._use_secret_manager = use_secret_manager
        self._client = client
        self._cache: dict[str, str] = {}

    def _get_client(self) -> Any | None:
        if self._client is not None:
            return self._client
        if not self._use_secret_manager or not self._project_id:
            return None
        try:
            from google.cloud import secretmanager

            self._client = secretmanager.SecretManagerServiceClient()
            return self._client
        except Exception as exc:  # pragma: no cover - defensive fallback
            logger.warning(
                "Secret Manager client initialization failed; falling back to environment variables.",
                extra={"event": "secret_manager_fallback", "details": {"error": type(exc).__name__}},
            )
            return None

    def get_secret(
        self,
        secret_name: str,
        env_var: str | None = None,
        version: str = "latest",
        default: str | None = None,
    ) -> str | None:
        """Retrieve a secret value without ever logging its contents.

        Lookup order:
        1. In-memory cache (keyed by ``secret_name:version``).
        2. Google Cloud Secret Manager when ``USE_SECRET_MANAGER=true`` and
           ``GOOGLE_CLOUD_PROJECT`` is configured.
        3. Local environment variable ``env_var`` (or ``secret_name``).
        4. Provided ``default``.
        """
        cache_key = f"{secret_name}:{version}"
        if cache_key in self._cache:
            return self._cache[cache_key]

        client = self._get_client()
        if client is not None and self._project_id:
            resource_name = (
                f"projects/{self._project_id}/secrets/{secret_name}/versions/{version}"
            )
            try:
                response = client.access_secret_version(request={"name": resource_name})
                payload_bytes: bytes = response.payload.data
                value = payload_bytes.decode("utf-8").strip()
                if value:
                    self._cache[cache_key] = value
                    return value
            except Exception as exc:
                logger.warning(
                    "Unable to access secret from Secret Manager; trying env fallback.",
                    extra={
                        "event": "secret_access_fallback",
                        "details": {"secret_name": secret_name, "error": type(exc).__name__},
                    },
                )

        env_key = env_var or secret_name
        env_val = os.environ.get(env_key)
        if env_val is not None and env_val.strip():
            cleaned = env_val.strip()
            self._cache[cache_key] = cleaned
            return cleaned

        return default

    def clear_cache(self) -> None:
        """Clear cached secret values."""
        self._cache.clear()


@lru_cache(maxsize=1)
def _default_secret_provider() -> SecretProvider:
    cfg = get_settings()
    return SecretProvider(
        project_id=cfg.gcp_project,
        use_secret_manager=cfg.use_secret_manager,
    )


def get_secret_provider(settings: Settings | None = None) -> SecretProvider:
    """Return a cached default SecretProvider, or build one for explicit ``settings``."""
    if settings is None:
        return _default_secret_provider()
    return SecretProvider(
        project_id=settings.gcp_project,
        use_secret_manager=settings.use_secret_manager,
    )


def reset_secret_provider_cache() -> None:
    """Clear the cached default SecretProvider singleton."""
    _default_secret_provider.cache_clear()
