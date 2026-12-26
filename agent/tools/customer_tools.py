from contextlib import closing
from typing import Any

from pydantic import ValidationError

from agent.db import database
from agent.db.models import Customer
from agent.tools._helpers import (
    error_response,
    success_response,
    validate_non_empty_str,
)


def get_customer(customer_id: str) -> dict[str, Any]:
    """Fetch a customer record by customer_id from the SQLite database."""
    normalized_id, err = validate_non_empty_str(customer_id, "customer_id")
    if err is not None or normalized_id is None:
        return error_response(err or "Invalid customer_id.", customer=None)

    with closing(database.get_connection()) as conn:
        row = conn.execute(
            """
            SELECT customer_id, name, email
            FROM customers
            WHERE customer_id = ?
            """,
            (normalized_id,),
        ).fetchone()

    if row is None:
        return error_response(
            f"Customer '{normalized_id}' not found.",
            customer=None,
        )

    try:
        customer = Customer.model_validate(dict(row))
    except ValidationError as exc:
        return error_response(
            f"Invalid customer record for '{normalized_id}': {exc}",
            customer=None,
        )

    return success_response(
        f"Customer '{normalized_id}' retrieved successfully.",
        customer=customer.model_dump(),
    )
