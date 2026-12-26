from datetime import timedelta
import json
from pathlib import Path
import sqlite3

import pytest

from agent.db import database
from agent.tools import (
    calculate_refund,
    check_return_eligibility,
    create_return,
    refund_tools,
)
from tests.conftest import FIXED_TODAY, insert_order_and_payment, insert_return


@pytest.mark.parametrize(
    ("order_id", "expected_days", "expected_refund"),
    [
        ("ORD1001", 16, 500000),
        ("ORD1004", 6, 300000),
        ("ORD1006", 21, 900000),
    ],
)
def test_seed_eligible_orders(
    isolated_db: Path,
    order_id: str,
    expected_days: int,
    expected_refund: int,
) -> None:
    elig = check_return_eligibility(order_id)
    assert elig["success"] is True
    assert elig["eligible"] is True
    assert elig["days_since_delivery"] == expected_days
    assert elig["remaining_refundable_paise"] == expected_refund

    refund = calculate_refund(order_id)
    assert refund["success"] is True
    assert refund["refund_amount_paise"] == expected_refund
    assert refund["remaining_refundable_paise"] == expected_refund


def test_seed_expired_order_ord1002(isolated_db: Path) -> None:
    elig = check_return_eligibility("ORD1002")
    assert elig["success"] is True
    assert elig["eligible"] is False
    assert elig["days_since_delivery"] == 55
    assert "expired" in elig["reason"].lower()

    refund = calculate_refund("ORD1002")
    assert refund["success"] is False
    assert refund["refund_amount_paise"] == 0
    assert "expired" in refund["error"].lower()

    created = create_return("ORD1002", "Late return")
    assert created["success"] is False
    assert created["return_record"] is None


@pytest.mark.parametrize("order_id", ["ORD1003", "ORD1005"])
def test_seed_non_delivered_orders_ineligible(
    isolated_db: Path,
    order_id: str,
) -> None:
    elig = check_return_eligibility(order_id)
    assert elig["success"] is True
    assert elig["eligible"] is False
    assert "delivered" in elig["reason"].lower()

    refund = calculate_refund(order_id)
    assert refund["success"] is False
    assert refund["refund_amount_paise"] == 0

    created = create_return(order_id, "Not wanted")
    assert created["success"] is False
    assert created["return_record"] is None


@pytest.mark.parametrize("status", ["placed", "processing", "shipped", "cancelled"])
def test_all_non_delivered_statuses_blocked(
    isolated_db: Path,
    status: str,
) -> None:
    order_id = f"ORD_{status.upper()}"
    insert_order_and_payment(
        isolated_db,
        order_id=order_id,
        status=status,
        delivered_at=None,
        payment_id=f"PAY_{status.upper()}",
    )

    elig = check_return_eligibility(order_id)
    assert elig["success"] is True
    assert elig["eligible"] is False

    refund = calculate_refund(order_id)
    assert refund["success"] is False
    assert refund["refund_amount_paise"] == 0

    created = create_return(order_id, "Test")
    assert created["success"] is False


@pytest.mark.parametrize(
    ("days_ago", "expected_eligible"),
    [
        (0, True),
        (29, True),
        (30, True),
        (31, False),
    ],
)
def test_30_day_return_window_boundaries(
    isolated_db: Path,
    days_ago: int,
    expected_eligible: bool,
) -> None:
    delivered_date = (FIXED_TODAY - timedelta(days=days_ago)).isoformat()
    order_id = f"ORD_DAY_{days_ago}"
    insert_order_and_payment(
        isolated_db,
        order_id=order_id,
        total_amount_paise=150000,
        status="delivered",
        delivered_at=delivered_date,
        payment_id=f"PAY_DAY_{days_ago}",
    )

    elig = check_return_eligibility(order_id)
    assert elig["success"] is True
    assert elig["eligible"] is expected_eligible
    assert elig["days_since_delivery"] == days_ago

    refund = calculate_refund(order_id)
    assert refund["success"] is expected_eligible
    assert refund["refund_amount_paise"] == (150000 if expected_eligible else 0)

    created = create_return(order_id, "Boundary check")
    assert created["success"] is expected_eligible


def test_iso_datetime_delivered_at_supported(isolated_db: Path) -> None:
    insert_order_and_payment(
        isolated_db,
        order_id="ORD_DT",
        delivered_at="2026-12-15T14:30:00",
        payment_id="PAY_DT",
    )
    elig = check_return_eligibility("ORD_DT")
    assert elig["success"] is True
    assert elig["eligible"] is True
    assert elig["days_since_delivery"] == 11


@pytest.mark.parametrize(
    "bad_delivered_at",
    [None, "", "not-a-date", "2026-12-30"],
)
def test_invalid_or_future_delivered_at(
    isolated_db: Path,
    bad_delivered_at: str | None,
) -> None:
    insert_order_and_payment(
        isolated_db,
        order_id="ORD_BAD_DATE",
        status="delivered",
        delivered_at=bad_delivered_at,
        payment_id="PAY_BAD_DATE",
    )

    elig = check_return_eligibility("ORD_BAD_DATE")
    assert elig["success"] is False
    assert elig["eligible"] is False

    refund = calculate_refund("ORD_BAD_DATE")
    assert refund["success"] is False
    assert refund["refund_amount_paise"] == 0

    created = create_return("ORD_BAD_DATE", "Damaged")
    assert created["success"] is False


def test_partial_prior_refund_caps_refund_to_remaining(isolated_db: Path) -> None:
    insert_order_and_payment(
        isolated_db,
        order_id="ORD_PARTIAL",
        total_amount_paise=500000,
        status="delivered",
        delivered_at="2026-12-20",
        payment_id="PAY_PARTIAL",
        payment_amount_paise=500000,
        refunded_amount_paise=320000,
    )

    elig = check_return_eligibility("ORD_PARTIAL")
    assert elig["success"] is True
    assert elig["eligible"] is True
    assert elig["remaining_refundable_paise"] == 180000

    refund = calculate_refund("ORD_PARTIAL")
    assert refund["success"] is True
    assert refund["already_refunded_paise"] == 320000
    assert refund["remaining_refundable_paise"] == 180000
    assert refund["refund_amount_paise"] == 180000
    assert refund["refund_amount_paise"] <= refund["remaining_refundable_paise"]

    created = create_return("ORD_PARTIAL", "Remaining item defective")
    assert created["success"] is True
    assert created["refund_amount_paise"] == 180000


def test_fully_refunded_delivered_order_rejected(isolated_db: Path) -> None:
    insert_order_and_payment(
        isolated_db,
        order_id="ORD_REFUNDED",
        total_amount_paise=200000,
        status="delivered",
        delivered_at="2026-12-20",
        payment_id="PAY_REFUNDED",
        payment_amount_paise=200000,
        refunded_amount_paise=200000,
    )

    elig = check_return_eligibility("ORD_REFUNDED")
    assert elig["success"] is True
    assert elig["eligible"] is False
    assert elig["remaining_refundable_paise"] == 0

    refund = calculate_refund("ORD_REFUNDED")
    assert refund["success"] is False
    assert refund["refund_amount_paise"] == 0

    created = create_return("ORD_REFUNDED", "Duplicate refund attempt")
    assert created["success"] is False


def test_zero_amount_order_rejected(isolated_db: Path) -> None:
    insert_order_and_payment(
        isolated_db,
        order_id="ORD_ZERO",
        total_amount_paise=0,
        status="delivered",
        delivered_at="2026-12-20",
        payment_id="PAY_ZERO",
        payment_amount_paise=0,
        refunded_amount_paise=0,
    )

    elig = check_return_eligibility("ORD_ZERO")
    assert elig["success"] is True
    assert elig["eligible"] is False

    refund = calculate_refund("ORD_ZERO")
    assert refund["success"] is False
    assert refund["refund_amount_paise"] == 0


def test_missing_payment_fails_validation(isolated_db: Path) -> None:
    insert_order_and_payment(
        isolated_db,
        order_id="ORD_NOPAY",
        total_amount_paise=300000,
        status="delivered",
        delivered_at="2026-12-20",
        payment_id=None,
    )

    elig = check_return_eligibility("ORD_NOPAY")
    assert elig["success"] is False
    assert elig["eligible"] is False
    assert "no payment record" in elig["error"].lower()

    refund = calculate_refund("ORD_NOPAY")
    assert refund["success"] is False
    assert refund["refund_amount_paise"] == 0

    created = create_return("ORD_NOPAY", "Missing payment")
    assert created["success"] is False


@pytest.mark.parametrize("paid_amount", [200000, 600000])
def test_payment_order_amount_mismatch_fails_validation(
    isolated_db: Path,
    paid_amount: int,
) -> None:
    insert_order_and_payment(
        isolated_db,
        order_id="ORD_MISMATCH",
        total_amount_paise=400000,
        status="delivered",
        delivered_at="2026-12-20",
        payment_id="PAY_MISMATCH",
        payment_amount_paise=paid_amount,
    )

    elig = check_return_eligibility("ORD_MISMATCH")
    assert elig["success"] is False
    assert elig["eligible"] is False
    assert "does not match" in elig["error"].lower()

    refund = calculate_refund("ORD_MISMATCH")
    assert refund["success"] is False
    assert refund["refund_amount_paise"] == 0

    created = create_return("ORD_MISMATCH", "Amount mismatch")
    assert created["success"] is False


def test_corrupt_payment_over_refunded_caught_by_validation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Ensure Python validation rejects payments with refunded > paid even without DB CHECK."""
    corrupt_db = tmp_path / "corrupt.db"
    conn = sqlite3.connect(corrupt_db)
    try:
        with conn:
            conn.executescript(
                """
                CREATE TABLE customers (customer_id TEXT PRIMARY KEY, name TEXT, email TEXT);
                CREATE TABLE orders (
                    order_id TEXT PRIMARY KEY, customer_id TEXT, total_amount_paise INTEGER,
                    status TEXT, delivered_at TEXT
                );
                CREATE TABLE payments (
                    payment_id TEXT PRIMARY KEY, order_id TEXT, amount_paise INTEGER,
                    refunded_amount_paise INTEGER
                );
                CREATE TABLE returns (
                    return_id TEXT PRIMARY KEY, order_id TEXT, reason TEXT,
                    status TEXT, created_at TEXT
                );
                INSERT INTO customers VALUES ('C1', 'Test', 't@example.com');
                INSERT INTO orders VALUES ('O1', 'C1', 10000, 'delivered', '2026-12-20');
                INSERT INTO payments VALUES ('P1', 'O1', 10000, 15000);
                """
            )
    finally:
        conn.close()

    monkeypatch.setattr(database, "DB_PATH", corrupt_db)
    monkeypatch.setattr(refund_tools, "_today", lambda: FIXED_TODAY)

    refund = calculate_refund("O1")
    assert refund["success"] is False
    assert refund["refund_amount_paise"] == 0
    assert "invalid payment record" in refund["error"].lower()


def test_create_return_happy_path_and_duplicate_blocked(isolated_db: Path) -> None:
    created = create_return("ORD1001", "  Item arrived scratched  ")
    assert created["success"] is True
    assert created["error"] is None
    assert created["refund_amount_paise"] == 500000
    assert created["return_record"] == {
        "return_id": "RET002",
        "order_id": "ORD1001",
        "reason": "Item arrived scratched",
        "status": "requested",
        "created_at": "2026-12-26",
    }

    # Eligibility and duplicate return creation are now blocked.
    elig_after = check_return_eligibility("ORD1001")
    assert elig_after["success"] is True
    assert elig_after["eligible"] is False
    assert "active return" in elig_after["reason"].lower()

    duplicate = create_return("ORD1001", "Duplicate request")
    assert duplicate["success"] is False
    assert duplicate["return_record"] is None

    # Refund calculation for the open 'requested' return remains available.
    refund_after = calculate_refund("ORD1001")
    assert refund_after["success"] is True
    assert refund_after["refund_amount_paise"] == 500000

    # Payment row must not be mutated when only creating a return request.
    conn = sqlite3.connect(isolated_db)
    try:
        refunded = conn.execute(
            "SELECT refunded_amount_paise FROM payments WHERE order_id = 'ORD1001'"
        ).fetchone()[0]
        assert refunded == 0
    finally:
        conn.close()


@pytest.mark.parametrize("status", ["requested", "approved", "completed"])
def test_existing_open_or_completed_return_blocks_create_return(
    isolated_db: Path,
    status: str,
) -> None:
    insert_return(
        isolated_db,
        return_id="RET100",
        order_id="ORD1004",
        status=status,
    )

    elig = check_return_eligibility("ORD1004")
    assert elig["success"] is True
    assert elig["eligible"] is False

    created = create_return("ORD1004", "Another attempt")
    assert created["success"] is False
    assert created["return_record"] is None

    refund = calculate_refund("ORD1004")
    if status == "completed":
        assert refund["success"] is False
        assert refund["refund_amount_paise"] == 0
    else:
        assert refund["success"] is True
        assert refund["refund_amount_paise"] == 300000


def test_rejected_return_within_window_allows_new_request(isolated_db: Path) -> None:
    insert_return(
        isolated_db,
        return_id="RET050",
        order_id="ORD1004",
        reason="Blurry photo",
        status="rejected",
    )

    elig = check_return_eligibility("ORD1004")
    assert elig["success"] is True
    assert elig["eligible"] is True

    created = create_return("ORD1004", "Uploaded clear photos of defect")
    assert created["success"] is True
    assert created["return_record"]["return_id"] == "RET051"
    assert created["return_record"]["status"] == "requested"


@pytest.mark.parametrize(
    ("order_id", "reason"),
    [
        ("", "Damaged"),
        ("   ", "Damaged"),
        (None, "Damaged"),
        ("ORD1001", ""),
        ("ORD1001", "   "),
        ("ORD1001", None),
        ("ORD9999", "Damaged"),
    ],
)
def test_create_return_invalid_inputs_and_missing_order(
    isolated_db: Path,
    order_id,
    reason,
) -> None:
    result = create_return(order_id, reason)
    assert result["success"] is False
    assert result["error"] is not None
    assert result["return_record"] is None
    assert result["refund_amount_paise"] == 0


def test_rejected_plus_requested_returns_still_blocks(isolated_db: Path) -> None:
    insert_return(
        isolated_db,
        return_id="RET060",
        order_id="ORD1006",
        reason="First attempt",
        status="rejected",
        created_at="2026-12-10",
    )
    insert_return(
        isolated_db,
        return_id="RET061",
        order_id="ORD1006",
        reason="Second attempt",
        status="requested",
        created_at="2026-12-12",
    )

    elig = check_return_eligibility("ORD1006")
    assert elig["success"] is True
    assert elig["eligible"] is False

    created = create_return("ORD1006", "Third attempt")
    assert created["success"] is False


def test_tool_outputs_are_json_serializable(isolated_db: Path) -> None:
    from agent.tools import get_customer, get_order, get_payment

    outputs = [
        get_customer("CUST001"),
        get_order("ORD1001"),
        get_payment("ORD1001"),
        check_return_eligibility("ORD1001"),
        calculate_refund("ORD1001"),
        create_return("ORD1001", "Defective"),
    ]
    for payload in outputs:
        serialized = json.dumps(payload)
        assert isinstance(serialized, str)


@pytest.mark.parametrize("bad_id", ["", "   ", None, 999])
def test_eligibility_and_refund_invalid_order_id(
    isolated_db: Path,
    bad_id,
) -> None:
    elig = check_return_eligibility(bad_id)
    assert elig["success"] is False
    assert elig["eligible"] is False

    refund = calculate_refund(bad_id)
    assert refund["success"] is False
    assert refund["refund_amount_paise"] == 0
