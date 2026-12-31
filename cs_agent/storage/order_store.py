"""Persistent SQLite store for synthetic NordicPeak orders, refunds, and tickets."""

from __future__ import annotations

import json
import sqlite3
import uuid
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path
from typing import Any

from cs_agent.config import Settings, get_settings
from cs_agent.schemas import OrderStatus, TicketPriority


class OrderStore:
    """SQLite-backed synthetic order & escalation ticket database."""

    def __init__(
        self,
        db_path: str | Path,
        seed_orders_path: str | Path | None = None,
    ) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.seed_orders_path = Path(seed_orders_path) if seed_orders_path is not None else None
        self._init_schema()
        if self.seed_orders_path is not None and self.seed_orders_path.is_file():
            self.seed_from_json(self.seed_orders_path)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path.as_posix())
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS orders (
                    order_id TEXT PRIMARY KEY,
                    customer_id TEXT NOT NULL,
                    customer_alias TEXT NOT NULL,
                    customer_tier TEXT NOT NULL,
                    status TEXT NOT NULL,
                    order_date TEXT NOT NULL,
                    delivery_date TEXT,
                    days_since_delivery INTEGER,
                    total_amount REAL NOT NULL,
                    refunded_amount REAL NOT NULL DEFAULT 0.0,
                    currency TEXT NOT NULL DEFAULT 'USD',
                    final_sale INTEGER NOT NULL DEFAULT 0,
                    carrier TEXT NOT NULL,
                    tracking_number TEXT,
                    items_json TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS refunds (
                    refund_id TEXT PRIMARY KEY,
                    order_id TEXT NOT NULL,
                    amount REAL NOT NULL,
                    reason TEXT NOT NULL,
                    reason_category TEXT NOT NULL,
                    hitl_confirmed INTEGER NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (order_id) REFERENCES orders(order_id)
                );

                CREATE TABLE IF NOT EXISTS escalation_tickets (
                    ticket_id TEXT PRIMARY KEY,
                    order_id TEXT,
                    priority TEXT NOT NULL,
                    issue_summary TEXT NOT NULL,
                    recommended_action TEXT NOT NULL,
                    sla_response_window TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )

    def seed_from_json(self, json_path: Path) -> int:
        """Idempotently load synthetic seed orders from JSON."""
        records = json.loads(json_path.read_text(encoding="utf-8"))
        inserted = 0
        with self._connect() as conn:
            for item in records:
                cur = conn.execute(
                    """
                    INSERT OR IGNORE INTO orders (
                        order_id, customer_id, customer_alias, customer_tier, status,
                        order_date, delivery_date, days_since_delivery, total_amount,
                        refunded_amount, currency, final_sale, carrier, tracking_number, items_json
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        item["order_id"],
                        item["customer_id"],
                        item["customer_alias"],
                        item["customer_tier"],
                        item["status"],
                        item["order_date"],
                        item.get("delivery_date"),
                        item.get("days_since_delivery"),
                        float(item["total_amount"]),
                        float(item.get("refunded_amount", 0.0)),
                        item.get("currency", "USD"),
                        1 if item.get("final_sale", False) else 0,
                        item["carrier"],
                        item.get("tracking_number"),
                        json.dumps(item["items"]),
                    ),
                )
                if cur.rowcount > 0:
                    inserted += 1
        return inserted

    def get_order(self, order_id: str) -> dict[str, Any] | None:
        """Retrieve a single order record by ID, or None if not found."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM orders WHERE order_id = ?",
                (order_id.upper(),),
            ).fetchone()
            if row is None:
                return None
            total = float(row["total_amount"])
            refunded = float(row["refunded_amount"])
            return {
                "order_id": str(row["order_id"]),
                "customer_id": str(row["customer_id"]),
                "customer_alias": str(row["customer_alias"]),
                "customer_tier": str(row["customer_tier"]),
                "status": OrderStatus(str(row["status"])),
                "order_date": str(row["order_date"]),
                "delivery_date": row["delivery_date"],
                "days_since_delivery": row["days_since_delivery"],
                "total_amount": total,
                "refunded_amount": refunded,
                "remaining_refundable_amount": round(max(0.0, total - refunded), 2),
                "currency": str(row["currency"]),
                "final_sale": bool(row["final_sale"]),
                "carrier": str(row["carrier"]),
                "tracking_number": row["tracking_number"],
                "items": json.loads(str(row["items_json"])),
            }

    def record_refund(
        self,
        *,
        order_id: str,
        refund_amount: float,
        reason: str,
        reason_category: str,
        hitl_confirmed: bool,
    ) -> dict[str, Any]:
        """Atomically record a refund and update the parent order's balance/status."""
        refund_id = f"REF-2026-{uuid.uuid4().hex[:6].upper()}"
        now_iso = datetime.now(tz=UTC).isoformat()
        with self._connect() as conn:
            row = conn.execute(
                "SELECT total_amount, refunded_amount, status FROM orders WHERE order_id = ?",
                (order_id,),
            ).fetchone()
            if row is None:
                raise KeyError(f"Order {order_id} does not exist.")

            total = float(row["total_amount"])
            prior_refunded = float(row["refunded_amount"])
            new_refunded = round(prior_refunded + refund_amount, 2)
            if new_refunded > round(total + 1e-6, 2):
                raise ValueError(
                    f"Refund ${refund_amount:.2f} exceeds remaining balance ${total - prior_refunded:.2f}."
                )

            new_status = (
                OrderStatus.REFUNDED
                if new_refunded >= round(total - 0.01, 2)
                else OrderStatus.PARTIALLY_REFUNDED
            )

            conn.execute(
                """
                INSERT INTO refunds
                    (refund_id, order_id, amount, reason, reason_category, hitl_confirmed, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    refund_id,
                    order_id,
                    round(refund_amount, 2),
                    reason,
                    reason_category,
                    1 if hitl_confirmed else 0,
                    now_iso,
                ),
            )
            conn.execute(
                "UPDATE orders SET refunded_amount = ?, status = ? WHERE order_id = ?",
                (new_refunded, new_status.value, order_id),
            )
            return {
                "refund_id": refund_id,
                "new_status": new_status,
                "new_refunded_amount": new_refunded,
            }

    def cancel_order(self, *, order_id: str) -> OrderStatus:
        """Mark an eligible pending/processing order as cancelled."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT status FROM orders WHERE order_id = ?",
                (order_id,),
            ).fetchone()
            if row is None:
                raise KeyError(f"Order {order_id} does not exist.")
            previous = OrderStatus(str(row["status"]))
            if previous not in (OrderStatus.PENDING, OrderStatus.PROCESSING):
                raise ValueError(f"Cannot cancel order in status '{previous.value}'.")
            conn.execute(
                "UPDATE orders SET status = ? WHERE order_id = ?",
                (OrderStatus.CANCELLED.value, order_id),
            )
            return previous

    def create_ticket(
        self,
        *,
        order_id: str | None,
        issue_summary: str,
        priority: TicketPriority,
        recommended_action: str,
    ) -> dict[str, Any]:
        """Persist an escalation ticket and return its metadata."""
        sla_map = {
            TicketPriority.URGENT: "2 business hours",
            TicketPriority.HIGH: "4 business hours",
            TicketPriority.MEDIUM: "1 business day",
            TicketPriority.LOW: "2 business days",
        }
        ticket_id = f"TKT-2026-{uuid.uuid4().hex[:6].upper()}"
        sla = sla_map[priority]
        now_iso = datetime.now(tz=UTC).isoformat()

        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO escalation_tickets
                    (ticket_id, order_id, priority, issue_summary, recommended_action, sla_response_window, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ticket_id,
                    order_id,
                    priority.value,
                    issue_summary,
                    recommended_action,
                    sla,
                    now_iso,
                ),
            )
        return {
            "ticket_id": ticket_id,
            "order_id": order_id,
            "priority": priority,
            "sla_response_window": sla,
            "issue_summary": issue_summary,
        }


@lru_cache(maxsize=1)
def _default_order_store() -> OrderStore:
    cfg = get_settings()
    return OrderStore(
        db_path=cfg.orders_db_path,
        seed_orders_path=cfg.seed_orders_path,
    )


def get_order_store(settings: Settings | None = None) -> OrderStore:
    """Return a cached default OrderStore, or build one for explicit ``settings``."""
    if settings is None:
        return _default_order_store()
    return OrderStore(
        db_path=settings.orders_db_path,
        seed_orders_path=settings.seed_orders_path,
    )


def reset_order_store_cache() -> None:
    """Clear the cached OrderStore singleton (for test isolation)."""
    _default_order_store.cache_clear()
