from contextlib import closing
from dataclasses import dataclass
from datetime import date, datetime
import re
import sqlite3
from typing import Any

from agent.db import database
from agent.db.models import Order, Payment, ReturnRecord
from agent.tools._helpers import (
    error_response,
    fetch_order_record,
    fetch_payment_record,
    fetch_returns_for_order,
    success_response,
    validate_non_empty_str,
)

RETURN_WINDOW_DAYS = 30
OPEN_RETURN_STATUSES = frozenset({"requested", "approved"})


@dataclass(frozen=True)
class _OrderAssessment:
    order: Order | None = None
    payment: Payment | None = None
    days_since_delivery: int | None = None
    remaining_refundable_paise: int | None = None
    refund_amount_paise: int = 0
    eligible_for_new_return: bool = False
    has_completed_return: bool = False
    reason: str = ""
    error: str | None = None


def _today() -> date:
    """Return the current local calendar date."""
    return date.today()


def _parse_delivery_date(delivered_at: str | None) -> tuple[date | None, str | None]:
    """Parse an ISO date or datetime string into a calendar date."""
    if not isinstance(delivered_at, str) or not delivered_at.strip():
        return None, "Delivered order is missing a 'delivered_at' timestamp."
    raw = delivered_at.strip()
    try:
        return date.fromisoformat(raw), None
    except ValueError:
        pass
    try:
        return datetime.fromisoformat(raw).date(), None
    except ValueError:
        return None, f"Invalid 'delivered_at' date format: '{delivered_at}'."


def _validate_order_and_payment(
    order: Order,
    payment: Payment | None,
    payment_err: str | None,
) -> str | None:
    """Validate payment presence and consistency with the order record."""
    if payment_err is not None or payment is None:
        return payment_err or f"No payment record found for order '{order.order_id}'."
    if payment.order_id != order.order_id:
        return (
            f"Payment '{payment.payment_id}' order_id '{payment.order_id}' "
            f"does not match order '{order.order_id}'."
        )
    if payment.amount_paise != order.total_amount_paise:
        return (
            f"Payment amount ({payment.amount_paise} paise) does not match "
            f"order total ({order.total_amount_paise} paise)."
        )
    return None


def _evaluate_return_history(
    order_id: str,
    returns: list[ReturnRecord],
) -> tuple[bool, bool, str | None]:
    """Check existing return records for completed or active returns."""
    for ret in returns:
        if ret.status == "completed":
            return (
                False,
                True,
                f"A completed return ({ret.return_id}) already exists for order '{order_id}'.",
            )
    for ret in returns:
        if ret.status in OPEN_RETURN_STATUSES:
            return (
                False,
                False,
                (
                    f"An active return ({ret.return_id}) with status '{ret.status}' "
                    f"already exists for order '{order_id}'."
                ),
            )
    return True, False, None


def _assess_order(
    conn: sqlite3.Connection,
    order_id: str,
    *,
    require_payment_on_non_delivered: bool,
) -> _OrderAssessment:
    """Evaluate order, payment, 30-day window, and existing return constraints in Python."""
    order, order_err = fetch_order_record(conn, order_id)
    if order_err is not None or order is None:
        msg = order_err or f"Order '{order_id}' not found."
        return _OrderAssessment(reason=msg, error=msg)

    payment, payment_err = fetch_payment_record(conn, order_id)
    remaining = payment.remaining_refundable_paise if payment is not None else None

    if order.status != "delivered":
        if require_payment_on_non_delivered:
            validation_err = _validate_order_and_payment(order, payment, payment_err)
            if validation_err is not None:
                return _OrderAssessment(
                    order=order,
                    payment=payment,
                    remaining_refundable_paise=remaining,
                    reason=validation_err,
                    error=validation_err,
                )
        msg = (
            f"Order status is '{order.status}'; "
            "only delivered orders are eligible for return."
        )
        return _OrderAssessment(
            order=order,
            payment=payment,
            remaining_refundable_paise=remaining,
            reason=msg,
        )

    validation_err = _validate_order_and_payment(order, payment, payment_err)
    if validation_err is not None or payment is None:
        msg = validation_err or f"No payment record found for order '{order_id}'."
        return _OrderAssessment(
            order=order,
            payment=payment,
            remaining_refundable_paise=remaining,
            reason=msg,
            error=msg,
        )

    delivered_date, date_err = _parse_delivery_date(order.delivered_at)
    if date_err is not None or delivered_date is None:
        msg = date_err or "Invalid delivery date."
        return _OrderAssessment(
            order=order,
            payment=payment,
            remaining_refundable_paise=remaining,
            reason=msg,
            error=msg,
        )

    days_since_delivery = (_today() - delivered_date).days
    if days_since_delivery < 0:
        msg = (
            f"Invalid delivery date '{order.delivered_at}': "
            "delivery date cannot be in the future."
        )
        return _OrderAssessment(
            order=order,
            payment=payment,
            days_since_delivery=days_since_delivery,
            remaining_refundable_paise=remaining,
            reason=msg,
            error=msg,
        )

    if days_since_delivery > RETURN_WINDOW_DAYS:
        msg = (
            f"Return window expired: delivered {days_since_delivery} days ago "
            f"(maximum allowed is {RETURN_WINDOW_DAYS} days)."
        )
        return _OrderAssessment(
            order=order,
            payment=payment,
            days_since_delivery=days_since_delivery,
            remaining_refundable_paise=remaining,
            reason=msg,
        )

    remaining_refundable = payment.remaining_refundable_paise
    if remaining_refundable <= 0:
        return _OrderAssessment(
            order=order,
            payment=payment,
            days_since_delivery=days_since_delivery,
            remaining_refundable_paise=0,
            reason=(
                "No refundable balance remaining: order has already been fully refunded "
                "(remaining refundable amount is 0 paise)."
            ),
        )

    # Cap refund at both order total and remaining refundable payment balance.
    refund_amount = min(order.total_amount_paise, remaining_refundable)

    returns, returns_err = fetch_returns_for_order(conn, order_id)
    if returns_err is not None or returns is None:
        msg = returns_err or f"Unable to validate return records for order '{order_id}'."
        return _OrderAssessment(
            order=order,
            payment=payment,
            days_since_delivery=days_since_delivery,
            remaining_refundable_paise=remaining_refundable,
            reason=msg,
            error=msg,
        )

    eligible_for_new, has_completed, history_reason = _evaluate_return_history(
        order_id, returns
    )
    if history_reason is not None:
        return _OrderAssessment(
            order=order,
            payment=payment,
            days_since_delivery=days_since_delivery,
            remaining_refundable_paise=remaining_refundable,
            refund_amount_paise=0 if has_completed else refund_amount,
            eligible_for_new_return=eligible_for_new,
            has_completed_return=has_completed,
            reason=history_reason,
        )

    return _OrderAssessment(
        order=order,
        payment=payment,
        days_since_delivery=days_since_delivery,
        remaining_refundable_paise=remaining_refundable,
        refund_amount_paise=refund_amount,
        eligible_for_new_return=True,
        reason=(
            f"Order is delivered, within the {RETURN_WINDOW_DAYS}-day return window, "
            "and has refundable balance."
        ),
    )


def _generate_next_return_id(conn: sqlite3.Connection) -> str:
    """Generate the next sequential RET### identifier."""
    rows = conn.execute("SELECT return_id FROM returns").fetchall()
    max_num = 0
    existing_ids: set[str] = set()
    for row in rows:
        rid = str(row["return_id"])
        existing_ids.add(rid)
        match = re.fullmatch(r"RET(\d+)", rid)
        if match:
            max_num = max(max_num, int(match.group(1)))

    next_num = max_num + 1
    candidate = f"RET{next_num:03d}"
    while candidate in existing_ids:
        next_num += 1
        candidate = f"RET{next_num:03d}"
    return candidate


def check_return_eligibility(order_id: str) -> dict[str, Any]:
    """Check whether an order is eligible for a return under the 30-day policy."""
    normalized_id, err = validate_non_empty_str(order_id, "order_id")
    if err is not None or normalized_id is None:
        msg = err or "Invalid order_id."
        return error_response(
            msg,
            eligible=False,
            order_id=order_id,
            days_since_delivery=None,
            return_window_days=RETURN_WINDOW_DAYS,
            remaining_refundable_paise=None,
            reason=msg,
        )

    with closing(database.get_connection()) as conn:
        assessment = _assess_order(
            conn,
            normalized_id,
            require_payment_on_non_delivered=False,
        )

    if assessment.error is not None:
        return error_response(
            assessment.error,
            eligible=False,
            order_id=normalized_id,
            days_since_delivery=assessment.days_since_delivery,
            return_window_days=RETURN_WINDOW_DAYS,
            remaining_refundable_paise=assessment.remaining_refundable_paise,
            reason=assessment.reason,
        )

    if assessment.eligible_for_new_return:
        return success_response(
            (
                f"Order '{normalized_id}' is eligible for return "
                f"({assessment.days_since_delivery} days since delivery; "
                f"remaining refundable: {assessment.remaining_refundable_paise} paise)."
            ),
            eligible=True,
            order_id=normalized_id,
            days_since_delivery=assessment.days_since_delivery,
            return_window_days=RETURN_WINDOW_DAYS,
            remaining_refundable_paise=assessment.remaining_refundable_paise,
            reason=assessment.reason,
        )

    return success_response(
        f"Order '{normalized_id}' is not eligible for return: {assessment.reason}",
        eligible=False,
        order_id=normalized_id,
        days_since_delivery=assessment.days_since_delivery,
        return_window_days=RETURN_WINDOW_DAYS,
        remaining_refundable_paise=assessment.remaining_refundable_paise,
        reason=assessment.reason,
    )


def calculate_refund(order_id: str) -> dict[str, Any]:
    """Validate order/payment records and calculate the refundable amount in paise."""
    normalized_id, err = validate_non_empty_str(order_id, "order_id")
    if err is not None or normalized_id is None:
        return error_response(
            err or "Invalid order_id.",
            order_id=order_id,
            payment_id=None,
            order_total_paise=None,
            paid_amount_paise=None,
            already_refunded_paise=None,
            remaining_refundable_paise=None,
            refund_amount_paise=0,
        )

    with closing(database.get_connection()) as conn:
        assessment = _assess_order(
            conn,
            normalized_id,
            require_payment_on_non_delivered=True,
        )

    order = assessment.order
    payment = assessment.payment
    base_fields = {
        "order_id": normalized_id,
        "payment_id": payment.payment_id if payment is not None else None,
        "order_total_paise": order.total_amount_paise if order is not None else None,
        "paid_amount_paise": payment.amount_paise if payment is not None else None,
        "already_refunded_paise": (
            payment.refunded_amount_paise if payment is not None else None
        ),
        "remaining_refundable_paise": assessment.remaining_refundable_paise,
    }

    if assessment.error is not None:
        return error_response(
            assessment.error,
            **base_fields,
            refund_amount_paise=0,
        )

    if (
        order is None
        or payment is None
        or order.status != "delivered"
        or assessment.days_since_delivery is None
        or assessment.days_since_delivery > RETURN_WINDOW_DAYS
        or (assessment.remaining_refundable_paise or 0) <= 0
        or assessment.has_completed_return
        or assessment.refund_amount_paise <= 0
    ):
        return error_response(
            assessment.reason,
            **base_fields,
            refund_amount_paise=0,
        )

    return success_response(
        f"Calculated refund of {assessment.refund_amount_paise} paise for order '{normalized_id}'.",
        **base_fields,
        refund_amount_paise=assessment.refund_amount_paise,
    )


def create_return(order_id: str, reason: str) -> dict[str, Any]:
    """Create a return request in SQLite after enforcing all eligibility and payment rules."""
    normalized_id, id_err = validate_non_empty_str(order_id, "order_id")
    if id_err is not None or normalized_id is None:
        return error_response(
            id_err or "Invalid order_id.",
            return_record=None,
            refund_amount_paise=0,
        )

    normalized_reason, reason_err = validate_non_empty_str(reason, "reason")
    if reason_err is not None or normalized_reason is None:
        return error_response(
            reason_err or "Invalid reason.",
            return_record=None,
            refund_amount_paise=0,
        )

    with closing(database.get_connection()) as conn:
        with conn:
            conn.execute("BEGIN IMMEDIATE")
            assessment = _assess_order(
                conn,
                normalized_id,
                require_payment_on_non_delivered=True,
            )

            if assessment.error is not None:
                return error_response(
                    assessment.error,
                    return_record=None,
                    refund_amount_paise=0,
                )

            if not assessment.eligible_for_new_return:
                return error_response(
                    assessment.reason,
                    return_record=None,
                    refund_amount_paise=0,
                )

            return_id = _generate_next_return_id(conn)
            created_at = _today().isoformat()
            record = ReturnRecord(
                return_id=return_id,
                order_id=normalized_id,
                reason=normalized_reason,
                status="requested",
                created_at=created_at,
            )

            conn.execute(
                """
                INSERT INTO returns (return_id, order_id, reason, status, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    record.return_id,
                    record.order_id,
                    record.reason,
                    record.status,
                    record.created_at,
                ),
            )

    return success_response(
        f"Return '{record.return_id}' created for order '{normalized_id}' with status 'requested'.",
        return_record=record.model_dump(),
        refund_amount_paise=assessment.refund_amount_paise,
    )
