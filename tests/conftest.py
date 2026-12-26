from datetime import date
from pathlib import Path
import sqlite3

import pytest

from agent.db import database, seed
from agent.tools import refund_tools

FIXED_TODAY = date(2026, 12, 26)


@pytest.fixture
def isolated_db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Provide an isolated seeded SQLite database for each test."""
    test_db_path = tmp_path / "test_agent_eval.db"
    monkeypatch.setattr(database, "DB_PATH", test_db_path)
    monkeypatch.setattr(refund_tools, "_today", lambda: FIXED_TODAY)
    seed.seed_database()
    return test_db_path


def insert_order_and_payment(
    db_path: Path,
    *,
    order_id: str,
    customer_id: str = "CUST001",
    total_amount_paise: int = 400000,
    status: str = "delivered",
    delivered_at: str | None = "2026-12-20",
    payment_id: str | None = "PAY999",
    payment_amount_paise: int | None = None,
    refunded_amount_paise: int = 0,
) -> None:
    """Insert a custom order and optional payment into the isolated test database."""
    conn = sqlite3.connect(db_path)
    try:
        conn.execute("PRAGMA foreign_keys = ON")
        with conn:
            conn.execute(
                """
                INSERT INTO orders (order_id, customer_id, total_amount_paise, status, delivered_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (order_id, customer_id, total_amount_paise, status, delivered_at),
            )
            if payment_id is not None:
                paid = (
                    total_amount_paise
                    if payment_amount_paise is None
                    else payment_amount_paise
                )
                conn.execute(
                    """
                    INSERT INTO payments (payment_id, order_id, amount_paise, refunded_amount_paise)
                    VALUES (?, ?, ?, ?)
                    """,
                    (payment_id, order_id, paid, refunded_amount_paise),
                )
    finally:
        conn.close()


def insert_return(
    db_path: Path,
    *,
    return_id: str,
    order_id: str,
    reason: str = "Test reason",
    status: str = "requested",
    created_at: str = "2026-12-24",
) -> None:
    """Insert a return row into the isolated test database."""
    conn = sqlite3.connect(db_path)
    try:
        conn.execute("PRAGMA foreign_keys = ON")
        with conn:
            conn.execute(
                """
                INSERT INTO returns (return_id, order_id, reason, status, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (return_id, order_id, reason, status, created_at),
            )
    finally:
        conn.close()
