from contextlib import closing
from typing import Any

from agent.db import database
from agent.tools._helpers import (
    error_response,
    fetch_order_record,
    fetch_payment_record,
    success_response,
    validate_non_empty_str,
)


def get_order(order_id: str) -> dict[str, Any]:
    """Fetch an order record by order_id from the SQLite database."""
    normalized_id, err = validate_non_empty_str(order_id, "order_id")
    if err is not None or normalized_id is None:
        return error_response(err or "Invalid order_id.", order=None)

    with closing(database.get_connection()) as conn:
        order, order_err = fetch_order_record(conn, normalized_id)

    if order_err is not None or order is None:
        return error_response(
            order_err or f"Order '{normalized_id}' not found.",
            order=None,
        )

    return success_response(
        f"Order '{normalized_id}' retrieved successfully.",
        order=order.model_dump(),
    )


def get_payment(order_id: str) -> dict[str, Any]:
    """Fetch a payment record by order_id from the SQLite database."""
    normalized_id, err = validate_non_empty_str(order_id, "order_id")
    if err is not None or normalized_id is None:
        return error_response(err or "Invalid order_id.", payment=None)

    with closing(database.get_connection()) as conn:
        order, order_err = fetch_order_record(conn, normalized_id)
        if order_err is not None or order is None:
            return error_response(
                order_err or f"Order '{normalized_id}' not found.",
                payment=None,
            )
        payment, payment_err = fetch_payment_record(conn, normalized_id)

    if payment_err is not None or payment is None:
        return error_response(
            payment_err or f"No payment record found for order '{normalized_id}'.",
            payment=None,
        )

    payment_data = {
        **payment.model_dump(),
        "remaining_refundable_paise": payment.remaining_refundable_paise,
    }
    return success_response(
        f"Payment for order '{normalized_id}' retrieved successfully.",
        payment=payment_data,
    )
