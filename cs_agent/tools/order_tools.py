"""Order lookup, HITL-protected refund/cancellation, and escalation ticket tools."""

from __future__ import annotations

import sqlite3
from typing import Any, Literal

from google.adk.tools.function_tool import FunctionTool
from google.adk.tools.tool_context import ToolContext
from pydantic import ValidationError

from cs_agent.config import Settings, get_settings
from cs_agent.observability.tracing import trace_span
from cs_agent.schemas import (
    CancelCustomerOrderInput,
    CancelCustomerOrderResult,
    CreateEscalationTicketInput,
    CreateEscalationTicketResult,
    GetOrderStatusInput,
    IssueOrderRefundInput,
    IssueOrderRefundResult,
    OrderLineItem,
    OrderStatus,
    OrderStatusResult,
    RefundReasonCategory,
    TicketPriority,
    ToolErrorResponse,
)
from cs_agent.security.pii_redactor import get_pii_redactor
from cs_agent.storage.order_store import get_order_store


def requires_refund_approval(
    order_id: str = "",
    refund_amount: float = 0.0,
    reason: str = "",
    **kwargs: Any,
) -> bool:
    """ADK FunctionTool confirmation predicate for ``issue_order_refund``.

    Requires explicit Human-in-the-Loop (HITL) approval whenever a refund is
    greater than or equal to the configured HITL threshold (default: $50.00).
    Accepts ``**kwargs`` because ADK passes bound tool parameters (including
    ``tool_context``) into confirmation callables.
    """
    del order_id, reason, kwargs
    threshold = get_settings().hitl_refund_threshold_usd
    try:
        return float(refund_amount) >= threshold
    except (TypeError, ValueError):
        return True


def get_customer_order_status(
    order_id: str,
    tool_context: ToolContext | None = None,
) -> dict[str, Any]:
    """Retrieves detailed status, delivery timing, items, and refund eligibility for an order.

    Use this tool FIRST whenever a customer asks about their shipment, requests
    a refund, or asks to cancel an order.

    Args:
        order_id: NordicPeak order identifier matching ``NP-YYYY-NNNN``
            (for example, ``"NP-2026-1001"``).

    Returns:
        A JSON-serializable dict matching ``OrderStatusResult`` on success:
        ``{"status": "success", "order_id": str, "order_status": str,
        "customer_tier": str, "order_date": str, "delivery_date": str | None,
        "days_since_delivery": int | None, "total_amount": float,
        "refunded_amount": float, "remaining_refundable_amount": float,
        "currency": "USD", "final_sale": bool, "carrier": str,
        "tracking_number": str | None, "items": list[dict]}``.
        On invalid order ID or missing order, returns ``ToolErrorResponse`` with
        ``status="error"``, ``error_code``, ``error_message``, and ``recovery_hint``.
    """
    with trace_span(
        "nordicpeak.tool.get_customer_order_status",
        attributes={"order.id": order_id},
    ) as span:
        try:
            validated = GetOrderStatusInput(order_id=order_id.strip().upper())
            store = get_order_store()
            record = store.get_order(validated.order_id)
            if record is None:
                return ToolErrorResponse(
                    error_code="ORDER_NOT_FOUND",
                    error_message=f"No NordicPeak order was found matching '{validated.order_id}'.",
                    recovery_hint=(
                        "Ask the customer to double-check their order confirmation "
                        "number (format NP-YYYY-NNNN) and offer to escalate if needed."
                    ),
                ).model_dump(mode="json")

            result = OrderStatusResult(
                order_id=record["order_id"],
                order_status=record["status"],
                customer_tier=record["customer_tier"],
                order_date=record["order_date"],
                delivery_date=record["delivery_date"],
                days_since_delivery=record["days_since_delivery"],
                total_amount=record["total_amount"],
                refunded_amount=record["refunded_amount"],
                remaining_refundable_amount=record["remaining_refundable_amount"],
                final_sale=record["final_sale"],
                carrier=record["carrier"],
                tracking_number=record["tracking_number"],
                items=[OrderLineItem(**item) for item in record["items"]],
            )
            span.set_attribute("order.status", result.order_status.value)
            span.set_attribute("order.total_amount", result.total_amount)
            if tool_context is not None:
                tool_context.state["customer_tier"] = result.customer_tier
                tool_context.state["last_order_id"] = result.order_id
            return result.model_dump(mode="json")
        except (ValidationError, ValueError) as exc:
            return ToolErrorResponse(
                error_code="INVALID_ORDER_ID_FORMAT",
                error_message=f"Invalid order ID '{order_id}': {exc}",
                recovery_hint=(
                    "Ask the customer for a valid NordicPeak order ID in the "
                    "format NP-YYYY-NNNN (for example, NP-2026-1001)."
                ),
            ).model_dump(mode="json")
        except sqlite3.Error as exc:
            return ToolErrorResponse(
                error_code="ORDER_STORE_READ_FAILED",
                error_message=f"Unable to read order status from store: {exc}",
                recovery_hint=(
                    "Inform the customer that order lookup is temporarily "
                    "unavailable and offer to open a support escalation ticket."
                ),
            ).model_dump(mode="json")


def issue_order_refund(
    order_id: str,
    refund_amount: float,
    reason: str,
    reason_category: Literal[
        "damaged_gear",
        "wrong_size",
        "not_as_described",
        "late_delivery",
        "other",
    ] = "other",
    tool_context: ToolContext | None = None,
) -> dict[str, Any]:
    """Issues a full or partial refund for an eligible NordicPeak customer order.

    Use this tool ONLY after checking order status with ``get_customer_order_status``.
    Refunds under $50.00 execute automatically when policy-eligible. Refunds of
    $50.00 to $500.00 require explicit Human-in-the-Loop (HITL) confirmation
    before mutating order state. Refunds exceeding $500.00 are strictly blocked.

    Args:
        order_id: NordicPeak order ID matching ``NP-YYYY-NNNN``.
        refund_amount: Positive USD refund amount, at most $500.00 and at most
            the order's remaining refundable balance.
        reason: Concise explanation of why the customer is requesting a refund
            (3 to 500 characters; must not include raw PII).
        reason_category: Standardized reason category: ``"damaged_gear"``,
            ``"wrong_size"``, ``"not_as_described"``, ``"late_delivery"``, or
            ``"other"``.

    Returns:
        A JSON-serializable dict matching ``IssueOrderRefundResult`` on execution
        or confirmation pause:
        ``{"status": "success" | "confirmation_required" | "rejected",
        "order_id": str, "refund_id": str | None, "refund_amount": float,
        "new_order_status": str | None, "hitl_approval_required": bool,
        "hitl_confirmed": bool, "settlement_estimate": str | None,
        "message": str}``.
        On policy or input failure, returns ``ToolErrorResponse`` with
        ``status="error"``, ``error_code``, ``error_message``, and ``recovery_hint``.
    """
    cfg = get_settings()
    with trace_span(
        "nordicpeak.tool.issue_order_refund",
        attributes={
            "order.id": order_id,
            "refund.amount": refund_amount,
            "refund.category": reason_category,
        },
    ) as span:
        # Explicit hard cap check before Pydantic schema so callers get a specific error code.
        if refund_amount > cfg.max_refund_amount_usd:
            return ToolErrorResponse(
                error_code="REFUND_CAP_EXCEEDED",
                error_message=(
                    f"Requested refund of ${refund_amount:.2f} exceeds the "
                    f"${cfg.max_refund_amount_usd:.2f} automated refund cap."
                ),
                recovery_hint=(
                    "Politely inform the customer that automated refunds are capped "
                    "at $500.00 under NordicPeak policy, and offer to call "
                    "create_escalation_ticket with priority='high' for supervisor approval."
                ),
            ).model_dump(mode="json")

        try:
            validated = IssueOrderRefundInput(
                order_id=order_id.strip().upper(),
                refund_amount=round(float(refund_amount), 2),
                reason=get_pii_redactor().redact_text(reason.strip()),
                reason_category=RefundReasonCategory(reason_category),
            )
        except (ValidationError, ValueError) as exc:
            return ToolErrorResponse(
                error_code="INVALID_REFUND_REQUEST",
                error_message=f"Refund request validation failed: {exc}",
                recovery_hint=(
                    "Verify the order ID matches NP-YYYY-NNNN, refund_amount is "
                    "greater than $0.00 and at most $500.00, and reason is 3-500 chars."
                ),
            ).model_dump(mode="json")

        try:
            store = get_order_store()
            order = store.get_order(validated.order_id)
            if order is None:
                return ToolErrorResponse(
                    error_code="ORDER_NOT_FOUND",
                    error_message=f"Order '{validated.order_id}' was not found.",
                    recovery_hint=(
                        "Ask the customer to confirm their order ID in format NP-YYYY-NNNN."
                    ),
                ).model_dump(mode="json")

            order_status: OrderStatus = order["status"]
            if order_status in (OrderStatus.REFUNDED, OrderStatus.CANCELLED):
                return ToolErrorResponse(
                    error_code="ORDER_ALREADY_CLOSED",
                    error_message=(
                        f"Order '{validated.order_id}' is already '{order_status.value}' "
                        "and cannot be refunded again."
                    ),
                    recovery_hint=(
                        "Explain that the order is already closed/refunded and offer "
                        "to open an escalation ticket if the customer believes there is a billing error."
                    ),
                ).model_dump(mode="json")

            if order_status in (OrderStatus.PENDING, OrderStatus.PROCESSING, OrderStatus.SHIPPED):
                return ToolErrorResponse(
                    error_code="ORDER_NOT_DELIVERED",
                    error_message=(
                        f"Order '{validated.order_id}' has status '{order_status.value}' "
                        "and has not been delivered yet."
                    ),
                    recovery_hint=(
                        "If status is pending/processing, offer cancel_customer_order instead. "
                        "If shipped, explain that refunds start after delivery or escalate for lost packages."
                    ),
                ).model_dump(mode="json")

            if order["final_sale"] and validated.reason_category != RefundReasonCategory.DAMAGED_GEAR:
                return ToolErrorResponse(
                    error_code="FINAL_SALE_NON_REFUNDABLE",
                    error_message=(
                        f"Order '{validated.order_id}' contains Clearance Final Sale gear "
                        "and is ineligible for standard refunds."
                    ),
                    recovery_hint=(
                        "Explain the Final Sale policy clearly. Note that damaged or defective "
                        "clearance items still qualify if reason_category='damaged_gear', or offer "
                        "to create an escalation ticket for exception review."
                    ),
                ).model_dump(mode="json")

            days_since = order["days_since_delivery"]
            window = (
                cfg.damaged_return_window_days
                if validated.reason_category == RefundReasonCategory.DAMAGED_GEAR
                else cfg.return_window_days
            )
            if days_since is not None and days_since > window:
                return ToolErrorResponse(
                    error_code="RETURN_WINDOW_EXPIRED",
                    error_message=(
                        f"Order '{validated.order_id}' was delivered {days_since} days ago, "
                        f"exceeding the {window}-day return window."
                    ),
                    recovery_hint=(
                        "Inform the customer that the return window has passed, mention "
                        "the Alpine Lifetime Warranty if the gear has a manufacturing defect, "
                        "and offer to open an escalation ticket if they request a goodwill review."
                    ),
                ).model_dump(mode="json")

            remaining = float(order["remaining_refundable_amount"])
            if validated.refund_amount > remaining:
                return ToolErrorResponse(
                    error_code="REFUND_EXCEEDS_BALANCE",
                    error_message=(
                        f"Requested refund ${validated.refund_amount:.2f} exceeds remaining "
                        f"refundable balance ${remaining:.2f} on order '{validated.order_id}'."
                    ),
                    recovery_hint=(
                        f"Inform the customer that the maximum remaining refundable amount "
                        f"for {validated.order_id} is ${remaining:.2f} and confirm if they want "
                        "to proceed with that amount."
                    ),
                ).model_dump(mode="json")

            # Defense-in-depth HITL confirmation check before mutating SQLite state
            needs_hitl = validated.refund_amount >= cfg.hitl_refund_threshold_usd
            hitl_confirmed = False
            if needs_hitl:
                confirmation = (
                    getattr(tool_context, "tool_confirmation", None)
                    if tool_context is not None
                    else None
                )
                if confirmation is None:
                    hint = (
                        f"Approve refund of ${validated.refund_amount:.2f} USD for NordicPeak "
                        f"order {validated.order_id} (reason: {validated.reason})?"
                    )
                    if tool_context is not None:
                        tool_context.request_confirmation(
                            hint=hint,
                            payload={
                                "action": "issue_order_refund",
                                "order_id": validated.order_id,
                                "refund_amount": validated.refund_amount,
                                "reason_category": validated.reason_category.value,
                            },
                        )
                    span.set_attribute("hitl.status", "confirmation_required")
                    return IssueOrderRefundResult(
                        status="confirmation_required",
                        order_id=validated.order_id,
                        refund_id=None,
                        refund_amount=validated.refund_amount,
                        new_order_status=order_status,
                        hitl_approval_required=True,
                        hitl_confirmed=False,
                        settlement_estimate=None,
                        message=(
                            f"Human confirmation is required before issuing a "
                            f"${validated.refund_amount:.2f} refund on {validated.order_id} "
                            f"(threshold: ${cfg.hitl_refund_threshold_usd:.2f})."
                        ),
                    ).model_dump(mode="json")
                if not confirmation.confirmed:
                    span.set_attribute("hitl.status", "rejected")
                    return IssueOrderRefundResult(
                        status="rejected",
                        order_id=validated.order_id,
                        refund_id=None,
                        refund_amount=validated.refund_amount,
                        new_order_status=order_status,
                        hitl_approval_required=True,
                        hitl_confirmed=False,
                        settlement_estimate=None,
                        message=(
                            f"Refund of ${validated.refund_amount:.2f} for order "
                            f"{validated.order_id} was declined during human confirmation."
                        ),
                    ).model_dump(mode="json")
                hitl_confirmed = True

            record = store.record_refund(
                order_id=validated.order_id,
                refund_amount=validated.refund_amount,
                reason=validated.reason,
                reason_category=validated.reason_category.value,
                hitl_confirmed=hitl_confirmed,
            )
            settlement = (
                "3-5 business days (Alpine Club)"
                if order["customer_tier"] == "Alpine Club"
                else "5-7 business days"
            )
            span.set_attribute("refund.id", record["refund_id"])
            span.set_attribute("hitl.confirmed", hitl_confirmed)
            return IssueOrderRefundResult(
                status="success",
                order_id=validated.order_id,
                refund_id=record["refund_id"],
                refund_amount=validated.refund_amount,
                new_order_status=record["new_status"],
                hitl_approval_required=needs_hitl,
                hitl_confirmed=hitl_confirmed,
                settlement_estimate=settlement,
                message=(
                    f"Refund {record['refund_id']} for ${validated.refund_amount:.2f} USD "
                    f"on order {validated.order_id} has been issued. Funds return in {settlement}."
                ),
            ).model_dump(mode="json")
        except (KeyError, ValueError, sqlite3.Error) as exc:
            return ToolErrorResponse(
                error_code="REFUND_EXECUTION_FAILED",
                error_message=f"Could not complete refund for '{validated.order_id}': {exc}",
                recovery_hint=(
                    "Do not retry mutating state blindly. Inform the customer and "
                    "offer to open a high-priority escalation ticket."
                ),
            ).model_dump(mode="json")


def cancel_customer_order(
    order_id: str,
    reason: str,
    tool_context: ToolContext | None = None,
) -> dict[str, Any]:
    """Cancels an unshipped NordicPeak order after mandatory human confirmation.

    Use this tool when a customer asks to cancel an order in ``pending`` or
    ``processing`` status. ALL cancellations require explicit Human-in-the-Loop
    (HITL) confirmation prior to mutating order state.

    Args:
        order_id: NordicPeak order ID matching ``NP-YYYY-NNNN``.
        reason: Concise explanation for the cancellation (3 to 500 characters).

    Returns:
        A JSON-serializable dict matching ``CancelCustomerOrderResult``:
        ``{"status": "success" | "confirmation_required" | "rejected",
        "order_id": str, "previous_status": str | None,
        "new_order_status": str | None, "hitl_confirmed": bool, "message": str}``.
        On ineligible status or invalid input, returns ``ToolErrorResponse`` with
        ``status="error"``, ``error_code``, ``error_message``, and ``recovery_hint``.
    """
    with trace_span(
        "nordicpeak.tool.cancel_customer_order",
        attributes={"order.id": order_id},
    ) as span:
        try:
            validated = CancelCustomerOrderInput(
                order_id=order_id.strip().upper(),
                reason=get_pii_redactor().redact_text(reason.strip()),
            )
        except (ValidationError, ValueError) as exc:
            return ToolErrorResponse(
                error_code="INVALID_CANCELLATION_REQUEST",
                error_message=f"Cancellation request failed validation: {exc}",
                recovery_hint=(
                    "Verify the order ID follows NP-YYYY-NNNN and provide a "
                    "cancellation reason (3-500 characters)."
                ),
            ).model_dump(mode="json")

        try:
            store = get_order_store()
            order = store.get_order(validated.order_id)
            if order is None:
                return ToolErrorResponse(
                    error_code="ORDER_NOT_FOUND",
                    error_message=f"Order '{validated.order_id}' was not found.",
                    recovery_hint=(
                        "Ask the customer to confirm their NordicPeak order ID (NP-YYYY-NNNN)."
                    ),
                ).model_dump(mode="json")

            current_status: OrderStatus = order["status"]
            if current_status not in (OrderStatus.PENDING, OrderStatus.PROCESSING):
                return ToolErrorResponse(
                    error_code="ORDER_NOT_CANCELLABLE",
                    error_message=(
                        f"Order '{validated.order_id}' is currently '{current_status.value}' "
                        "and can no longer be cancelled."
                    ),
                    recovery_hint=(
                        "Explain that only pending or processing orders can be cancelled. "
                        "If shipped or delivered, guide the customer through our 30-day "
                        "return/refund process after delivery."
                    ),
                ).model_dump(mode="json")

            # Mandatory HITL check for ALL order cancellations
            confirmation = (
                getattr(tool_context, "tool_confirmation", None)
                if tool_context is not None
                else None
            )
            if confirmation is None:
                hint = (
                    f"Confirm permanent cancellation of NordicPeak order "
                    f"{validated.order_id} (${order['total_amount']:.2f}; reason: {validated.reason})?"
                )
                if tool_context is not None:
                    tool_context.request_confirmation(
                        hint=hint,
                        payload={
                            "action": "cancel_customer_order",
                            "order_id": validated.order_id,
                            "total_amount": order["total_amount"],
                            "reason": validated.reason,
                        },
                    )
                span.set_attribute("hitl.status", "confirmation_required")
                return CancelCustomerOrderResult(
                    status="confirmation_required",
                    order_id=validated.order_id,
                    previous_status=current_status,
                    new_order_status=current_status,
                    hitl_confirmed=False,
                    message=(
                        f"Explicit human confirmation is required before cancelling "
                        f"order {validated.order_id}."
                    ),
                ).model_dump(mode="json")

            if not confirmation.confirmed:
                span.set_attribute("hitl.status", "rejected")
                return CancelCustomerOrderResult(
                    status="rejected",
                    order_id=validated.order_id,
                    previous_status=current_status,
                    new_order_status=current_status,
                    hitl_confirmed=False,
                    message=(
                        f"Cancellation of order {validated.order_id} was rejected; "
                        "order remains active."
                    ),
                ).model_dump(mode="json")

            previous = store.cancel_order(order_id=validated.order_id)
            span.set_attribute("hitl.confirmed", True)
            return CancelCustomerOrderResult(
                status="success",
                order_id=validated.order_id,
                previous_status=previous,
                new_order_status=OrderStatus.CANCELLED,
                hitl_confirmed=True,
                message=(
                    f"Order {validated.order_id} has been cancelled prior to shipment. "
                    "Any pending authorization hold will release within 3-5 business days."
                ),
            ).model_dump(mode="json")
        except (KeyError, ValueError, sqlite3.Error) as exc:
            return ToolErrorResponse(
                error_code="CANCELLATION_EXECUTION_FAILED",
                error_message=f"Could not cancel order '{validated.order_id}': {exc}",
                recovery_hint=(
                    "Inform the customer of the issue and offer to create an urgent "
                    "escalation ticket so warehouse fulfillment can intercept the shipment."
                ),
            ).model_dump(mode="json")


def create_escalation_ticket(
    issue_summary: str,
    priority: Literal["low", "medium", "high", "urgent"] = "medium",
    order_id: str | None = None,
    recommended_action: str = "",
    tool_context: ToolContext | None = None,
) -> dict[str, Any]:
    """Creates a persisted supervisor escalation ticket for complex or capped cases.

    Use this tool when a refund exceeds the $500.00 automated cap, a shipment is
    lost in transit, a customer requests a policy exception, or an issue cannot
    be resolved automatically.

    Args:
        issue_summary: Clear factual description of the customer's issue
            (10 to 1000 characters; PII is automatically scrubbed before storage).
        priority: Ticket urgency; one of ``"low"``, ``"medium"``, ``"high"``,
            or ``"urgent"``. Use ``"high"`` for >$500 refund escalations.
        order_id: Optional NordicPeak order ID matching ``NP-YYYY-NNNN``.
        recommended_action: Optional next step suggested for the human supervisor
            (up to 500 characters).

    Returns:
        A JSON-serializable dict matching ``CreateEscalationTicketResult``:
        ``{"status": "success", "ticket_id": str, "order_id": str | None,
        "priority": str, "sla_response_window": str, "summary_stored": str,
        "message": str}``.
        On validation or storage errors, returns ``ToolErrorResponse`` with
        ``status="error"``, ``error_code``, ``error_message``, and ``recovery_hint``.
    """
    with trace_span(
        "nordicpeak.tool.create_escalation_ticket",
        attributes={"ticket.priority": priority, "order.id": order_id or "none"},
    ) as span:
        try:
            redactor = get_pii_redactor()
            cleaned_order_id = order_id.strip().upper() if order_id else None
            validated = CreateEscalationTicketInput(
                order_id=cleaned_order_id,
                issue_summary=redactor.redact_text(issue_summary.strip()),
                priority=TicketPriority(priority),
                recommended_action=redactor.redact_text(recommended_action.strip()),
            )
            store = get_order_store()
            created = store.create_ticket(
                order_id=validated.order_id,
                issue_summary=validated.issue_summary,
                priority=validated.priority,
                recommended_action=validated.recommended_action,
            )
            result = CreateEscalationTicketResult(
                ticket_id=created["ticket_id"],
                order_id=created["order_id"],
                priority=created["priority"],
                sla_response_window=created["sla_response_window"],
                summary_stored=created["issue_summary"],
                message=(
                    f"Escalation ticket {created['ticket_id']} ({created['priority'].value} priority) "
                    f"has been created. A NordicPeak specialist will follow up within "
                    f"{created['sla_response_window']}."
                ),
            )
            span.set_attribute("ticket.id", result.ticket_id)
            if tool_context is not None:
                tool_context.state["last_escalation_ticket_id"] = result.ticket_id
            return result.model_dump(mode="json")
        except (ValidationError, ValueError) as exc:
            return ToolErrorResponse(
                error_code="INVALID_ESCALATION_TICKET",
                error_message=f"Escalation ticket validation failed: {exc}",
                recovery_hint=(
                    "Ensure issue_summary is at least 10 characters, priority is "
                    "'low', 'medium', 'high', or 'urgent', and order_id (if supplied) "
                    "matches NP-YYYY-NNNN."
                ),
            ).model_dump(mode="json")
        except sqlite3.Error as exc:
            return ToolErrorResponse(
                error_code="TICKET_STORE_WRITE_FAILED",
                error_message=f"Failed to persist escalation ticket: {exc}",
                recovery_hint=(
                    "Apologize for the ticketing outage and advise the customer to "
                    "contact NordicPeak Support referencing their order ID."
                ),
            ).model_dump(mode="json")


def build_order_tools(settings: Settings | None = None) -> list[Any]:
    """Assemble order tools with ADK FunctionTool HITL confirmation hooks."""
    del settings
    return [
        FunctionTool(get_customer_order_status),
        FunctionTool(issue_order_refund, require_confirmation=requires_refund_approval),
        FunctionTool(cancel_customer_order, require_confirmation=True),
        FunctionTool(create_escalation_ticket),
    ]
