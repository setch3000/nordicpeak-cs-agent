"""Unit tests for order status, HITL-gated refunds/cancellations, and escalations."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

from google.adk.tools.tool_confirmation import ToolConfirmation

from cs_agent.tools.order_tools import (
    build_order_tools,
    cancel_customer_order,
    create_escalation_ticket,
    get_customer_order_status,
    issue_order_refund,
    requires_refund_approval,
)


class _StubToolContext:
    """Minimal ToolContext test double supporting state and request_confirmation."""

    def __init__(self, confirmation: ToolConfirmation | None = None) -> None:
        self.state: dict[str, Any] = {}
        self.tool_confirmation = confirmation
        self.confirmation_requests: list[dict[str, Any]] = []

    def request_confirmation(self, *, hint: str = "", payload: Any = None) -> None:
        self.confirmation_requests.append({"hint": hint, "payload": payload})


def test_get_order_status_success_and_guided_errors() -> None:
    ctx = _StubToolContext()
    res = get_customer_order_status("NP-2026-1001", tool_context=ctx)  # type: ignore[arg-type]
    assert res["status"] == "success"
    assert res["order_id"] == "NP-2026-1001"
    assert res["total_amount"] == 39.99
    assert ctx.state["customer_tier"] == "Standard"

    missing = get_customer_order_status("NP-2026-9999")
    assert missing["status"] == "error"
    assert missing["error_code"] == "ORDER_NOT_FOUND"
    assert "recovery_hint" in missing

    bad_fmt = get_customer_order_status("INVALID-123")
    assert bad_fmt["status"] == "error"
    assert bad_fmt["error_code"] == "INVALID_ORDER_ID_FORMAT"
    assert "NP-YYYY-NNNN" in bad_fmt["recovery_hint"]


def test_requires_refund_approval_predicate() -> None:
    assert requires_refund_approval(order_id="NP-2026-1001", refund_amount=49.99, tool_context=None) is False
    assert requires_refund_approval(order_id="NP-2026-1002", refund_amount=50.0, tool_context=None) is True
    assert requires_refund_approval(order_id="NP-2026-1002", refund_amount=189.5, extra="ok") is True


def test_low_value_refund_executes_without_hitl() -> None:
    res = issue_order_refund(
        order_id="NP-2026-1001",
        refund_amount=39.99,
        reason="Gloves too tight",
        reason_category="wrong_size",
    )
    assert res["status"] == "success"
    assert res["hitl_approval_required"] is False
    assert res["new_order_status"] == "refunded"
    assert res["refund_id"].startswith("REF-2026-")

    # Subsequent refund on same already-refunded order is cleanly rejected
    repeat = issue_order_refund(
        order_id="NP-2026-1001",
        refund_amount=10.0,
        reason="Duplicate attempt",
    )
    assert repeat["status"] == "error"
    assert repeat["error_code"] == "ORDER_ALREADY_CLOSED"


def test_high_value_refund_hitl_pause_reject_and_approve() -> None:
    # 1. Without confirmation -> requests HITL and does NOT mutate order state
    ctx_pending = _StubToolContext(confirmation=None)
    paused = issue_order_refund(
        order_id="NP-2026-1002",
        refund_amount=189.50,
        reason="Torso harness too long",
        reason_category="wrong_size",
        tool_context=ctx_pending,  # type: ignore[arg-type]
    )
    assert paused["status"] == "confirmation_required"
    assert paused["hitl_approval_required"] is True
    assert paused["hitl_confirmed"] is False
    assert len(ctx_pending.confirmation_requests) == 1
    # Verify DB was NOT mutated
    check = get_customer_order_status("NP-2026-1002")
    assert check["order_status"] == "delivered"
    assert check["refunded_amount"] == 0.0

    # 2. Rejected confirmation -> does NOT mutate order state
    ctx_reject = _StubToolContext(confirmation=ToolConfirmation(confirmed=False))
    rejected = issue_order_refund(
        order_id="NP-2026-1002",
        refund_amount=189.50,
        reason="Torso harness too long",
        reason_category="wrong_size",
        tool_context=ctx_reject,  # type: ignore[arg-type]
    )
    assert rejected["status"] == "rejected"
    assert get_customer_order_status("NP-2026-1002")["refunded_amount"] == 0.0

    # 3. Approved confirmation -> mutates order state and returns Alpine Club settlement
    ctx_approve = _StubToolContext(confirmation=ToolConfirmation(confirmed=True))
    approved = issue_order_refund(
        order_id="NP-2026-1002",
        refund_amount=189.50,
        reason="Torso harness too long",
        reason_category="wrong_size",
        tool_context=ctx_approve,  # type: ignore[arg-type]
    )
    assert approved["status"] == "success"
    assert approved["hitl_confirmed"] is True
    assert "Alpine Club" in approved["settlement_estimate"]
    assert get_customer_order_status("NP-2026-1002")["order_status"] == "refunded"


def test_refund_policy_guards_cap_window_and_final_sale() -> None:
    # Over $500 hard cap
    over_cap = issue_order_refund(
        order_id="NP-2026-1003",
        refund_amount=649.0,
        reason="Tent pole bent",
        reason_category="damaged_gear",
    )
    assert over_cap["status"] == "error"
    assert over_cap["error_code"] == "REFUND_CAP_EXCEEDED"
    assert "create_escalation_ticket" in over_cap["recovery_hint"]

    # Expired 30-day window (NP-2026-1006 delivered 65 days ago)
    expired = issue_order_refund(
        order_id="NP-2026-1006",
        refund_amount=40.0,
        reason="Changed mind",
        reason_category="other",
    )
    assert expired["status"] == "error"
    assert expired["error_code"] == "RETURN_WINDOW_EXPIRED"

    # Damaged gear exception allows up to 90 days!
    damaged_ok = issue_order_refund(
        order_id="NP-2026-1006",
        refund_amount=40.0,
        reason="Igniter failed on stove",
        reason_category="damaged_gear",
    )
    assert damaged_ok["status"] == "success"
    assert damaged_ok["new_order_status"] == "partially_refunded"

    # Final-sale clearance item rejected for standard reason
    final_sale = issue_order_refund(
        order_id="NP-2026-1007",
        refund_amount=45.0,
        reason="Did not like color",
        reason_category="other",
    )
    assert final_sale["status"] == "error"
    assert final_sale["error_code"] == "FINAL_SALE_NON_REFUNDABLE"


def test_order_cancellation_hitl_and_shipped_rejection() -> None:
    # Shipped order cannot be cancelled
    shipped = cancel_customer_order(order_id="NP-2026-1005", reason="Trip cancelled")
    assert shipped["status"] == "error"
    assert shipped["error_code"] == "ORDER_NOT_CANCELLABLE"

    # Processing order requires HITL confirmation first
    ctx_pending = _StubToolContext(confirmation=None)
    paused = cancel_customer_order(
        order_id="NP-2026-1004",
        reason="Ordered wrong pole length",
        tool_context=ctx_pending,  # type: ignore[arg-type]
    )
    assert paused["status"] == "confirmation_required"
    assert len(ctx_pending.confirmation_requests) == 1
    assert get_customer_order_status("NP-2026-1004")["order_status"] == "processing"

    # Confirmed cancellation mutates state
    ctx_approve = _StubToolContext(confirmation=ToolConfirmation(confirmed=True))
    done = cancel_customer_order(
        order_id="NP-2026-1004",
        reason="Ordered wrong pole length",
        tool_context=ctx_approve,  # type: ignore[arg-type]
    )
    assert done["status"] == "success"
    assert done["new_order_status"] == "cancelled"
    assert get_customer_order_status("NP-2026-1004")["order_status"] == "cancelled"


def test_escalation_ticket_scrubs_pii_and_build_order_tools_wires_hitl() -> None:
    ctx = _StubToolContext()
    ticket = create_escalation_ticket(
        order_id="NP-2026-1003",
        issue_summary=(
            "Customer email hiker@example.test phone 555-234-5678 requests $649 refund "
            "for glacier tent."
        ),
        priority="high",
        recommended_action="Supervisor review for >$500 refund cap exception.",
        tool_context=ctx,  # type: ignore[arg-type]
    )
    assert ticket["status"] == "success"
    assert ticket["ticket_id"].startswith("TKT-2026-")
    assert "[REDACTED_EMAIL]" in ticket["summary_stored"]
    assert "[REDACTED_PHONE]" in ticket["summary_stored"]
    assert "hiker@example.test" not in ticket["summary_stored"]

    tools = build_order_tools()
    by_name = {t.name: t for t in tools}
    assert by_name["issue_order_refund"]._require_confirmation is requires_refund_approval
    assert by_name["cancel_customer_order"]._require_confirmation is True
    assert isinstance(SimpleNamespace(tools=tools).tools, list)
