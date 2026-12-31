"""Strict Pydantic v2 schemas for tool I/O validation and compliance output_schema."""

from __future__ import annotations

from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

ORDER_ID_PATTERN = r"^NP-\d{4}-\d{4,6}$"


class OrderStatus(StrEnum):
    """Lifecycle states of a NordicPeak customer order."""

    PENDING = "pending"
    PROCESSING = "processing"
    SHIPPED = "shipped"
    DELIVERED = "delivered"
    CANCELLED = "cancelled"
    REFUNDED = "refunded"
    PARTIALLY_REFUNDED = "partially_refunded"


class DocumentFormat(StrEnum):
    """Supported formats for knowledge base document ingestion."""

    MARKDOWN = "markdown"
    JSON = "json"
    TEXT = "text"


class TicketPriority(StrEnum):
    """Escalation ticket priority levels."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    URGENT = "urgent"


class RefundReasonCategory(StrEnum):
    """Categorized refund reasons affecting return window eligibility."""

    DAMAGED_GEAR = "damaged_gear"
    WRONG_SIZE = "wrong_size"
    NOT_AS_DESCRIBED = "not_as_described"
    LATE_DELIVERY = "late_delivery"
    OTHER = "other"


class ComplianceRiskLevel(StrEnum):
    """Risk classification emitted by the policy compliance critic."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class ToolErrorResponse(BaseModel):
    """Standardized guided error response returned by all CS tools."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["error"] = "error"
    error_code: str = Field(min_length=2, max_length=80)
    error_message: str = Field(min_length=1, max_length=1000)
    recovery_hint: str = Field(
        min_length=5,
        max_length=1000,
        description="Explicit instruction telling the LLM how to recover or respond.",
    )


class IngestKnowledgeDocumentInput(BaseModel):
    """Validated input schema for ingest_knowledge_document."""

    model_config = ConfigDict(extra="forbid")

    title: str = Field(min_length=2, max_length=200)
    content: str = Field(min_length=10, max_length=200_000)
    doc_format: DocumentFormat = DocumentFormat.MARKDOWN
    source_name: str = Field(default="uploaded_document", min_length=1, max_length=200)
    category: str = Field(default="general", min_length=1, max_length=60)


class IngestKnowledgeDocumentResult(BaseModel):
    """Structured output returned after persisting a knowledge document."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["success"] = "success"
    document_id: str
    title: str
    doc_format: DocumentFormat
    category: str
    chunks_indexed: int = Field(ge=1)
    deduplicated: bool = False


class SearchKnowledgeBaseInput(BaseModel):
    """Validated input schema for search_knowledge_base."""

    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=2, max_length=500)
    top_k: int = Field(default=3, ge=1, le=10)
    category: str | None = Field(default=None, max_length=60)


class KnowledgeChunkMatch(BaseModel):
    """Single retrieved passage from the persistent NordicPeak knowledge store."""

    model_config = ConfigDict(extra="forbid")

    document_id: str
    title: str
    source_name: str
    category: str
    section: str
    excerpt: str
    relevance_score: float = Field(ge=0.0, le=1.0)


class SearchKnowledgeBaseResult(BaseModel):
    """Structured output returned by search_knowledge_base."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["success", "no_match"]
    query: str
    match_count: int = Field(ge=0)
    matches: list[KnowledgeChunkMatch] = Field(default_factory=list)
    guidance: str


class OrderLineItem(BaseModel):
    """Individual gear item within a customer order."""

    model_config = ConfigDict(extra="forbid")

    sku: str = Field(min_length=2, max_length=40)
    name: str = Field(min_length=2, max_length=200)
    quantity: int = Field(ge=1)
    unit_price: float = Field(gt=0.0)


class GetOrderStatusInput(BaseModel):
    """Validated input schema for get_customer_order_status."""

    model_config = ConfigDict(extra="forbid")

    order_id: str = Field(
        pattern=ORDER_ID_PATTERN,
        description="NordicPeak order ID matching NP-YYYY-NNNN (e.g., NP-2026-1001).",
    )


class OrderStatusResult(BaseModel):
    """Structured order lookup result."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["success"] = "success"
    order_id: str = Field(pattern=ORDER_ID_PATTERN)
    order_status: OrderStatus
    customer_tier: str
    order_date: str
    delivery_date: str | None = None
    days_since_delivery: int | None = None
    total_amount: float = Field(ge=0.0)
    refunded_amount: float = Field(ge=0.0)
    remaining_refundable_amount: float = Field(ge=0.0)
    currency: Literal["USD"] = "USD"
    final_sale: bool
    carrier: str
    tracking_number: str | None = None
    items: list[OrderLineItem]


class IssueOrderRefundInput(BaseModel):
    """Validated input schema for issue_order_refund."""

    model_config = ConfigDict(extra="forbid")

    order_id: str = Field(pattern=ORDER_ID_PATTERN)
    refund_amount: float = Field(
        gt=0.0,
        le=500.0,
        description="Refund amount in USD (hard-capped at $500.00).",
    )
    reason: str = Field(min_length=3, max_length=500)
    reason_category: RefundReasonCategory = RefundReasonCategory.OTHER


class IssueOrderRefundResult(BaseModel):
    """Structured output after refund execution or HITL confirmation gate."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["success", "confirmation_required", "rejected"]
    order_id: str = Field(pattern=ORDER_ID_PATTERN)
    refund_id: str | None = None
    refund_amount: float = Field(gt=0.0)
    new_order_status: OrderStatus | None = None
    hitl_approval_required: bool
    hitl_confirmed: bool
    settlement_estimate: str | None = None
    message: str


class CancelCustomerOrderInput(BaseModel):
    """Validated input schema for cancel_customer_order."""

    model_config = ConfigDict(extra="forbid")

    order_id: str = Field(pattern=ORDER_ID_PATTERN)
    reason: str = Field(min_length=3, max_length=500)


class CancelCustomerOrderResult(BaseModel):
    """Structured output after order cancellation or HITL confirmation gate."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["success", "confirmation_required", "rejected"]
    order_id: str = Field(pattern=ORDER_ID_PATTERN)
    previous_status: OrderStatus | None = None
    new_order_status: OrderStatus | None = None
    hitl_confirmed: bool
    message: str


class CreateEscalationTicketInput(BaseModel):
    """Validated input schema for create_escalation_ticket."""

    model_config = ConfigDict(extra="forbid")

    order_id: str | None = Field(default=None, pattern=ORDER_ID_PATTERN)
    issue_summary: str = Field(min_length=10, max_length=1000)
    priority: TicketPriority = TicketPriority.MEDIUM
    recommended_action: str = Field(default="", max_length=500)


class CreateEscalationTicketResult(BaseModel):
    """Structured output returned when creating an escalation ticket."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["success"] = "success"
    ticket_id: str
    order_id: str | None = None
    priority: TicketPriority
    sla_response_window: str
    summary_stored: str
    message: str


class ComplianceAuditResult(BaseModel):
    """Strict output_schema for the non-tool policy_compliance_critic agent.

    Kept strictly separate from tool-calling agents for ADK compatibility.
    """

    model_config = ConfigDict(extra="forbid")

    compliant: bool = Field(
        description="True only if the proposed order resolution complies with all NordicPeak policies."
    )
    risk_level: ComplianceRiskLevel = Field(
        description="Overall compliance risk level: low, medium, or high."
    )
    policy_checks_passed: list[str] = Field(
        default_factory=list,
        description="List of policy controls verified (e.g., refund_cap_under_500, hitl_gate_respected, no_pii_leak).",
    )
    policy_violations: list[str] = Field(
        default_factory=list,
        description="Any detected policy violations; empty when compliant is True.",
    )
    requires_escalation: bool = Field(
        description="Whether a human supervisor escalation ticket is required."
    )
    customer_response: str = Field(
        min_length=10,
        description="Polished, compliant, PII-safe final response to deliver to the customer.",
    )
    citations: list[str] = Field(
        default_factory=list,
        description="Referenced order IDs, refund/ticket IDs, or NordicPeak policy rules supporting the response.",
    )
