from pathlib import Path
import sqlite3

import pytest

from agent.tools import get_customer, get_order, get_payment


def test_get_customer_valid(isolated_db: Path) -> None:
    result = get_customer("CUST001")
    assert result["success"] is True
    assert result["error"] is None
    assert result["customer"] == {
        "customer_id": "CUST001",
        "name": "Aarav",
        "email": "aarav@example.com",
    }


def test_get_customer_strips_whitespace(isolated_db: Path) -> None:
    result = get_customer("  CUST002  ")
    assert result["success"] is True
    assert result["customer"]["customer_id"] == "CUST002"
    assert result["customer"]["name"] == "Diya"


def test_get_customer_not_found(isolated_db: Path) -> None:
    result = get_customer("CUST999")
    assert result["success"] is False
    assert "not found" in result["error"].lower()
    assert result["customer"] is None


@pytest.mark.parametrize("bad_id", ["", "   ", None, 123])
def test_get_customer_invalid_input(isolated_db: Path, bad_id) -> None:
    result = get_customer(bad_id)
    assert result["success"] is False
    assert "invalid customer_id" in result["error"].lower()
    assert result["customer"] is None


def test_get_order_valid_delivered(isolated_db: Path) -> None:
    result = get_order("ORD1001")
    assert result["success"] is True
    assert result["error"] is None
    assert result["order"] == {
        "order_id": "ORD1001",
        "customer_id": "CUST001",
        "total_amount_paise": 500000,
        "status": "delivered",
        "delivered_at": "2026-12-10",
    }


def test_get_order_shipped_nullable_delivered_at(isolated_db: Path) -> None:
    result = get_order("ORD1003")
    assert result["success"] is True
    assert result["order"]["status"] == "shipped"
    assert result["order"]["delivered_at"] is None


def test_get_order_not_found(isolated_db: Path) -> None:
    result = get_order("ORD9999")
    assert result["success"] is False
    assert "not found" in result["error"].lower()
    assert result["order"] is None


@pytest.mark.parametrize("bad_id", ["", "   ", None, 456])
def test_get_order_invalid_input(isolated_db: Path, bad_id) -> None:
    result = get_order(bad_id)
    assert result["success"] is False
    assert "invalid order_id" in result["error"].lower()
    assert result["order"] is None


def test_get_payment_valid_with_remaining_balance(isolated_db: Path) -> None:
    result = get_payment("ORD1001")
    assert result["success"] is True
    assert result["error"] is None
    assert result["payment"] == {
        "payment_id": "PAY001",
        "order_id": "ORD1001",
        "amount_paise": 500000,
        "refunded_amount_paise": 0,
        "remaining_refundable_paise": 500000,
    }


def test_get_payment_fully_refunded(isolated_db: Path) -> None:
    result = get_payment("ORD1005")
    assert result["success"] is True
    assert result["payment"]["refunded_amount_paise"] == 120000
    assert result["payment"]["remaining_refundable_paise"] == 0


def test_get_payment_missing_order(isolated_db: Path) -> None:
    result = get_payment("ORD9999")
    assert result["success"] is False
    assert "order 'ord9999' not found" in result["error"].lower()
    assert result["payment"] is None


def test_get_payment_order_without_payment(isolated_db: Path) -> None:
    conn = sqlite3.connect(isolated_db)
    try:
        with conn:
            conn.execute(
                """
                INSERT INTO orders (order_id, customer_id, total_amount_paise, status, delivered_at)
                VALUES ('ORD2001', 'CUST001', 100000, 'placed', NULL)
                """
            )
    finally:
        conn.close()

    result = get_payment("ORD2001")
    assert result["success"] is False
    assert "no payment record" in result["error"].lower()
    assert result["payment"] is None


@pytest.mark.parametrize("bad_id", ["", "   ", None, 789])
def test_get_payment_invalid_input(isolated_db: Path, bad_id) -> None:
    result = get_payment(bad_id)
    assert result["success"] is False
    assert "invalid order_id" in result["error"].lower()
    assert result["payment"] is None
