"""Unit tests for strict Pydantic v2 tool and compliance output schemas."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from cs_agent.schemas import (
    ComplianceAuditResult,
    ComplianceRiskLevel,
    CreateEscalationTicketInput,
    DocumentFormat,
    GetOrderStatusInput,
    IngestKnowledgeDocumentInput,
    IssueOrderRefundInput,
    RefundReasonCategory,
    TicketPriority,
    ToolErrorResponse,
)


def test_order_id_regex_validation() -> None:
    valid = GetOrderStatusInput(order_id="NP-2026-1001")
    assert valid.order_id == "NP-2026-1001"

    for invalid_id in ("ORD-1234", "NP-26-1001", "NP-2026-12", "123456", "NP-2026-1001; DROP"):
        with pytest.raises(ValidationError):
            GetOrderStatusInput(order_id=invalid_id)


def test_issue_refund_schema_enforces_bounds() -> None:
    valid = IssueOrderRefundInput(
        order_id="NP-2026-1002",
        refund_amount=500.0,
        reason="Broken frame buckle on arrival",
        reason_category=RefundReasonCategory.DAMAGED_GEAR,
    )
    assert valid.refund_amount == 500.0

    with pytest.raises(ValidationError):
        IssueOrderRefundInput(
            order_id="NP-2026-1002",
            refund_amount=500.01,
            reason="Over hard cap",
        )

    with pytest.raises(ValidationError):
        IssueOrderRefundInput(
            order_id="NP-2026-1002",
            refund_amount=0.0,
            reason="Zero refund invalid",
        )


def test_ingest_document_and_ticket_schemas() -> None:
    doc = IngestKnowledgeDocumentInput(
        title="Winter Tent Setup",
        content="Always guy out all four storm lines in high alpine wind.",
        doc_format=DocumentFormat.MARKDOWN,
        category="product",
    )
    assert doc.doc_format == DocumentFormat.MARKDOWN

    with pytest.raises(ValidationError):
        IngestKnowledgeDocumentInput(title="X", content="short")

    ticket = CreateEscalationTicketInput(
        order_id="NP-2026-1003",
        issue_summary="Refund request exceeds $500 automated cap; needs supervisor.",
        priority=TicketPriority.HIGH,
    )
    assert ticket.priority == TicketPriority.HIGH


def test_compliance_audit_result_schema_and_tool_error_schema() -> None:
    audit = ComplianceAuditResult(
        compliant=True,
        risk_level=ComplianceRiskLevel.LOW,
        policy_checks_passed=["refund_cap_under_500", "no_pii_leak"],
        policy_violations=[],
        requires_escalation=False,
        customer_response="Your $39.99 refund for order NP-2026-1001 has been processed.",
        citations=["NP-2026-1001", "Return, Refund & Cancellation Policy"],
    )
    dumped = audit.model_dump(mode="json")
    assert dumped["compliant"] is True
    assert dumped["risk_level"] == "low"

    with pytest.raises(ValidationError):
        ComplianceAuditResult(
            compliant=True,
            risk_level="invalid_level",  # type: ignore[arg-type]
            requires_escalation=False,
            customer_response="Too short",
        )

    err = ToolErrorResponse(
        error_code="ORDER_NOT_FOUND",
        error_message="Order not found.",
        recovery_hint="Ask customer to verify their order ID.",
    )
    assert err.status == "error"
