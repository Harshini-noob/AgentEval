from typing import Annotated, Literal

from pydantic import AfterValidator, BaseModel, Field, StrictInt, model_validator

OrderStatus = Literal["placed", "processing", "shipped", "delivered", "cancelled"]
ReturnStatus = Literal["requested", "approved", "rejected", "completed"]


def _require_non_empty(value: str) -> str:
    stripped = value.strip()
    if not stripped:
        raise ValueError("must be a non-empty string")
    return stripped


NonEmptyStr = Annotated[str, AfterValidator(_require_non_empty)]
NonNegativeInt = Annotated[StrictInt, Field(ge=0)]


class Customer(BaseModel):
    """Validated customer record."""

    customer_id: NonEmptyStr
    name: NonEmptyStr
    email: NonEmptyStr


class Order(BaseModel):
    """Validated order record."""

    order_id: NonEmptyStr
    customer_id: NonEmptyStr
    total_amount_paise: NonNegativeInt
    status: OrderStatus
    delivered_at: str | None = None


class Payment(BaseModel):
    """Validated payment record."""

    payment_id: NonEmptyStr
    order_id: NonEmptyStr
    amount_paise: NonNegativeInt
    refunded_amount_paise: NonNegativeInt = 0

    @model_validator(mode="after")
    def _validate_refund_bounds(self) -> "Payment":
        if self.refunded_amount_paise > self.amount_paise:
            raise ValueError(
                "refunded_amount_paise cannot exceed amount_paise"
            )
        return self

    @property
    def remaining_refundable_paise(self) -> int:
        """Compute remaining refundable amount in paise."""
        return self.amount_paise - self.refunded_amount_paise


class ReturnRecord(BaseModel):
    """Validated return record."""

    return_id: NonEmptyStr
    order_id: NonEmptyStr
    reason: NonEmptyStr
    status: ReturnStatus
    created_at: NonEmptyStr
