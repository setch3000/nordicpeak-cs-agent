"""PII redaction using Google Cloud DLP with deterministic regex fallback.

Actively wired into:
1. Structured JSON logging filter (before log emission).
2. Tool telemetry callbacks (before_tool_callback / after_tool_callback).
3. Async memory consolidation pipeline (before storing session memories).

The Cloud DLP client is lazily initialized only when ``USE_CLOUD_DLP=true`` and
``GOOGLE_CLOUD_PROJECT`` is configured, keeping imports and offline tests 100%
credential-free.
"""

from __future__ import annotations

import copy
import logging
import re
from functools import lru_cache
from typing import Any

from cs_agent.config import Settings, get_settings

logger = logging.getLogger(__name__)

# Compiled deterministic PII patterns (ordered to prevent partial overlap)
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
_CREDIT_CARD_CANDIDATE_RE = re.compile(
    r"(?<![A-Za-z0-9-])(?:\d{4}[-\s]?){3}\d{3,4}(?![A-Za-z0-9-])"
    r"|(?<![A-Za-z0-9-])\d{4}[-\s]?\d{6}[-\s]?\d{5}(?![A-Za-z0-9-])"
)
# Matches US/international phone formats while explicitly excluding NP-YYYY-NNNN order IDs
_PHONE_RE = re.compile(
    r"(?<![A-Za-z0-9-])(?:\+?1[-.\s]?)?(?:\(\d{3}\)|\d{3})[-.\s]\d{3}[-.\s]\d{4}\b"
)
_POSTAL_ADDRESS_RE = re.compile(
    r"\b\d{1,5}\s+[A-Za-z0-9][A-Za-z0-9.\- ]{1,38}\s+"
    r"(?:Street|St|Avenue|Ave|Road|Rd|Boulevard|Blvd|Drive|Dr|Lane|Ln|"
    r"Court|Ct|Way|Parkway|Pkwy|Trail|Trl|Terrace|Ter|Circle|Cir|Place|Pl)\.?"
    r"(?:,\s*[A-Za-z.\- ]{2,28}(?:,\s*[A-Z]{2}(?:\s+\d{5}(?:-\d{4})?)?)?)?",
    re.IGNORECASE,
)

_DLP_INFO_TYPES = (
    "EMAIL_ADDRESS",
    "PHONE_NUMBER",
    "CREDIT_CARD_NUMBER",
    "US_SOCIAL_SECURITY_NUMBER",
    "STREET_ADDRESS",
)


def _passes_luhn(digits: str) -> bool:
    """Return True if a digit string satisfies the Luhn checksum."""
    if not digits.isdigit() or not (13 <= len(digits) <= 19):
        return False
    total = 0
    reverse_digits = digits[::-1]
    for idx, ch in enumerate(reverse_digits):
        val = int(ch)
        if idx % 2 == 1:
            val *= 2
            if val > 9:
                val -= 9
        total += val
    return total % 10 == 0


def _scrub_credit_card(match: re.Match[str]) -> str:
    candidate = match.group(0)
    digits = re.sub(r"\D", "", candidate)
    # Redact valid Luhn cards AND common 15-16 digit synthetic card formats
    if _passes_luhn(digits) or len(digits) in (15, 16):
        return "[REDACTED_CREDIT_CARD]"
    return candidate


class PIIRedactor:
    """Redacts PII via Google Cloud DLP (optional) plus deterministic regex rules."""

    def __init__(
        self,
        project_id: str | None = None,
        use_cloud_dlp: bool = False,
        dlp_client: Any | None = None,
    ) -> None:
        self._project_id = project_id
        self._use_cloud_dlp = use_cloud_dlp
        self._dlp_client = dlp_client
        self._dlp_init_failed = False

    def _get_dlp_client(self) -> Any | None:
        if self._dlp_client is not None:
            return self._dlp_client
        if not self._use_cloud_dlp or not self._project_id or self._dlp_init_failed:
            return None
        try:
            from google.cloud import dlp_v2

            self._dlp_client = dlp_v2.DlpServiceClient()
            return self._dlp_client
        except Exception:
            self._dlp_init_failed = True
            return None

    def _redact_with_cloud_dlp(self, text: str) -> str:
        client = self._get_dlp_client()
        if client is None or not self._project_id:
            return text
        try:
            parent = f"projects/{self._project_id}/locations/global"
            inspect_config = {
                "info_types": [{"name": info_type} for info_type in _DLP_INFO_TYPES]
            }
            deidentify_config = {
                "info_type_transformations": {
                    "transformations": [
                        {
                            "primitive_transformation": {
                                "replace_with_info_type_config": {}
                            }
                        }
                    ]
                }
            }
            response = client.deidentify_content(
                request={
                    "parent": parent,
                    "deidentify_config": deidentify_config,
                    "inspect_config": inspect_config,
                    "item": {"value": text},
                }
            )
            return str(response.item.value)
        except Exception:
            # Never break request or logging flow; deterministic regex runs next.
            return text

    @staticmethod
    def redact_with_regex(text: str) -> str:
        """Apply deterministic regex redaction for common PII categories."""
        redacted = _EMAIL_RE.sub("[REDACTED_EMAIL]", text)
        redacted = _SSN_RE.sub("[REDACTED_SSN]", redacted)
        redacted = _CREDIT_CARD_CANDIDATE_RE.sub(_scrub_credit_card, redacted)
        redacted = _PHONE_RE.sub("[REDACTED_PHONE]", redacted)
        redacted = _POSTAL_ADDRESS_RE.sub("[REDACTED_ADDRESS]", redacted)
        return redacted

    def redact_text(self, text: str) -> str:
        """Scrub PII from a string using Cloud DLP (if enabled) plus regex defense."""
        if not text:
            return text
        working = self._redact_with_cloud_dlp(text) if self._use_cloud_dlp else text
        return self.redact_with_regex(working)

    def redact_value(self, value: Any) -> Any:
        """Recursively scrub PII from strings, mappings, lists, and tuples."""
        if isinstance(value, str):
            return self.redact_text(value)
        if isinstance(value, dict):
            return {str(k): self.redact_value(v) for k, v in value.items()}
        if isinstance(value, list):
            return [self.redact_value(item) for item in value]
        if isinstance(value, tuple):
            return tuple(self.redact_value(item) for item in value)
        return value

    def redact_mapping(self, mapping: dict[str, Any] | None) -> dict[str, Any]:
        """Return a deep copy of a dictionary with all string values scrubbed."""
        if not mapping:
            return {}
        return {str(k): self.redact_value(v) for k, v in mapping.items()}

    def redact_session_copy(self, session: Any) -> Any:
        """Create a PII-redacted copy of an ADK Session before memory storage.

        Redacts text parts, function call arguments, function response payloads,
        and string values inside ``session.state`` without mutating the live session.
        """
        cloned = copy.deepcopy(session)

        if hasattr(cloned, "state") and isinstance(cloned.state, dict):
            cloned.state = self.redact_mapping(cloned.state)

        events = getattr(cloned, "events", None) or []
        for event in events:
            content = getattr(event, "content", None)
            parts = getattr(content, "parts", None) if content is not None else None
            if not parts:
                continue
            for part in parts:
                if getattr(part, "text", None):
                    part.text = self.redact_text(part.text)
                func_call = getattr(part, "function_call", None)
                if func_call is not None and getattr(func_call, "args", None):
                    func_call.args = self.redact_mapping(dict(func_call.args))
                func_resp = getattr(part, "function_response", None)
                if func_resp is not None and getattr(func_resp, "response", None):
                    if isinstance(func_resp.response, dict):
                        func_resp.response = self.redact_mapping(func_resp.response)
        return cloned


@lru_cache(maxsize=1)
def _default_pii_redactor() -> PIIRedactor:
    cfg = get_settings()
    return PIIRedactor(
        project_id=cfg.gcp_project,
        use_cloud_dlp=cfg.use_cloud_dlp,
    )


def get_pii_redactor(settings: Settings | None = None) -> PIIRedactor:
    """Return a cached default PIIRedactor, or build one for explicit ``settings``."""
    if settings is None:
        return _default_pii_redactor()
    return PIIRedactor(
        project_id=settings.gcp_project,
        use_cloud_dlp=settings.use_cloud_dlp,
    )


def reset_pii_redactor_cache() -> None:
    """Clear the cached default PIIRedactor singleton."""
    _default_pii_redactor.cache_clear()
