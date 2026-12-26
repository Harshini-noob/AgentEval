import sqlite3
from typing import Any

from pydantic import ValidationError

from agent.db.models import Order, Payment, ReturnRecord


def validate_non_empty_str(
    value: Any,
    field_name: str,
) -> tuple[str | None, str | None]:
    """Validate and strip a required string input."""
    if not isinstance(value, str):
        return None, f"Invalid {field_name}: must be a non-empty string."
    stripped = value.strip()
    if not stripped:
        return None, f"Invalid {field_name}: must be a non-empty string."
    return stripped, None


def success_response(message: str, **fields: Any) -> dict[str, Any]:
    """Build a standardized successful tool response."""
    return {
        "success": True,
        "message": message,
        "error": None,
        **fields,
    }


def error_response(message: str, **fields: Any) -> dict[str, Any]:
    """Build a standardized error tool response."""
    return {
        "success": False,
        "message": message,
        "error": message,
        **fields,
    }


def fetch_order_record(
    conn: sqlite3.Connection,
    order_id: str,
) -> tuple[Order | None, str | None]:
    """Fetch and validate an order record by ID."""
    row = conn.execute(
        """
        SELECT order_id, customer_id, total_amount_paise, status, delivered_at
        FROM orders
        WHERE order_id = ?
        """,
        (order_id,),
    ).fetchone()
    if row is None:
        return None, f"Order '{order_id}' not found."
    try:
        return Order.model_validate(dict(row)), None
    except ValidationError as exc:
        return None, f"Invalid order record for '{order_id}': {exc}"


def fetch_payment_record(
    conn: sqlite3.Connection,
    order_id: str,
) -> tuple[Payment | None, str | None]:
    """Fetch and validate a payment record by order ID."""
    row = conn.execute(
        """
        SELECT payment_id, order_id, amount_paise, refunded_amount_paise
        FROM payments
        WHERE order_id = ?
        """,
        (order_id,),
    ).fetchone()
    if row is None:
        return None, f"No payment record found for order '{order_id}'."
    try:
        return Payment.model_validate(dict(row)), None
    except ValidationError as exc:
        return None, f"Invalid payment record for order '{order_id}': {exc}"


def fetch_returns_for_order(
    conn: sqlite3.Connection,
    order_id: str,
) -> tuple[list[ReturnRecord] | None, str | None]:
    """Fetch and validate all return records associated with an order ID."""
    rows = conn.execute(
        """
        SELECT return_id, order_id, reason, status, created_at
        FROM returns
        WHERE order_id = ?
        ORDER BY created_at DESC, rowid DESC
        """,
        (order_id,),
    ).fetchall()
    returns: list[ReturnRecord] = []
    for row in rows:
        try:
            returns.append(ReturnRecord.model_validate(dict(row)))
        except ValidationError as exc:
            return None, f"Invalid return record for order '{order_id}': {exc}"
    return returns, None
