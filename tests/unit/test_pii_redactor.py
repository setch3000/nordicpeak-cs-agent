"""Unit tests for PIIRedactor (regex + mocked Cloud DLP + session copy scrubbing)."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

from google.genai import types as genai_types

from cs_agent.security.pii_redactor import PIIRedactor


def test_regex_redacts_all_pii_and_preserves_order_ids() -> None:
    redactor = PIIRedactor(use_cloud_dlp=False)
    sample = (
        "Order NP-2026-1002 ($189.50) for alex.lindholm@example.test, "
        "phone (206) 555-0199, card 4111-1111-1111-1111, SSN 123-45-6789, "
        "shipping to 742 Evergreen Terrace, Seattle, WA 98101."
    )
    scrubbed = redactor.redact_text(sample)

    assert "NP-2026-1002" in scrubbed
    assert "$189.50" in scrubbed
    assert "[REDACTED_EMAIL]" in scrubbed
    assert "[REDACTED_PHONE]" in scrubbed
    assert "[REDACTED_CREDIT_CARD]" in scrubbed
    assert "[REDACTED_SSN]" in scrubbed
    assert "[REDACTED_ADDRESS]" in scrubbed

    for forbidden in (
        "alex.lindholm@example.test",
        "555-0199",
        "4111-1111-1111-1111",
        "123-45-6789",
        "742 Evergreen Terrace",
    ):
        assert forbidden not in scrubbed


def test_cloud_dlp_client_invocation_mock() -> None:
    calls: list[dict[str, Any]] = []

    class _FakeDlpClient:
        def deidentify_content(self, *, request: dict[str, Any]) -> Any:
            calls.append(request)
            val = request["item"]["value"].replace("secret@example.test", "[EMAIL_ADDRESS]")
            return SimpleNamespace(item=SimpleNamespace(value=val))

    redactor = PIIRedactor(
        project_id="demo-proj",
        use_cloud_dlp=True,
        dlp_client=_FakeDlpClient(),
    )
    out = redactor.redact_text("Reach me at secret@example.test or 555-123-4567")
    assert len(calls) == 1
    assert "[EMAIL_ADDRESS]" in out
    assert "[REDACTED_PHONE]" in out
    assert "secret@example.test" not in out


def test_redact_session_copy_does_not_mutate_original() -> None:
    redactor = PIIRedactor(use_cloud_dlp=False)
    original_event = SimpleNamespace(
        content=genai_types.Content(
            role="user",
            parts=[genai_types.Part(text="Email me at climber@example.test about NP-2026-1001")],
        )
    )
    original_session = SimpleNamespace(
        id="sess-pii",
        user_id="user-1",
        state={"contact": "climber@example.test", "order": "NP-2026-1001"},
        events=[original_event],
    )

    scrubbed = redactor.redact_session_copy(original_session)
    assert scrubbed.state["contact"] == "[REDACTED_EMAIL]"
    assert scrubbed.state["order"] == "NP-2026-1001"
    assert "[REDACTED_EMAIL]" in scrubbed.events[0].content.parts[0].text
    assert "climber@example.test" not in scrubbed.events[0].content.parts[0].text
    # Original remains untouched
    assert original_session.state["contact"] == "climber@example.test"
