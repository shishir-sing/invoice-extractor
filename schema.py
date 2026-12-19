"""Pydantic schema for structured invoice extraction."""

import re
from typing import Literal
from pydantic import BaseModel, Field, field_validator

ConfidenceLevel = Literal["high", "medium", "low"]

# Shared field lists for scoring (Stage 2) and human review (Stage 3)
ALL_FIELDS = (
    "vendor_name",
    "invoice_number",
    "invoice_date",
    "gstin",
    "subtotal",
    "tax_amount",
    "total_amount",
    "currency",
)
MONEY_FIELDS = ("subtotal", "tax_amount", "total_amount")
# Only these 5 fields are supported by the MIDD dataset and used in scoring/routing
SCORED_FIELDS = (
    "vendor_name",
    "gstin",
    "invoice_number",
    "invoice_date",
    "total_amount",
)


class TextField(BaseModel):
    value: str | None = Field(default=None, description="Extracted string or null if absent/unreadable.")
    confidence: ConfidenceLevel = Field(description="Confidence level: high, medium, or low.")


class NumberField(BaseModel):
    value: float | None = Field(default=None, description="Plain number with no symbols/commas, or null.")
    confidence: ConfidenceLevel = Field(description="Confidence level: high, medium, or low.")


class InvoiceExtraction(BaseModel):
    vendor_name: TextField
    invoice_number: TextField
    invoice_date: TextField
    gstin: TextField
    subtotal: NumberField
    tax_amount: NumberField
    total_amount: NumberField
    currency: TextField

    @field_validator("invoice_date")
    @classmethod
    def check_date_format(cls, field: TextField) -> TextField:
        # Enforce YYYY-MM-DD when a date is present; triggers retry on malformed dates
        if field.value is not None and not re.fullmatch(r"\d{4}-\d{2}-\d{2}", field.value.strip()):
            raise ValueError(f"invoice_date must be YYYY-MM-DD, got: {field.value}")
        return field

    @field_validator("currency")
    @classmethod
    def check_currency_iso(cls, field: TextField) -> TextField:
        # Enforce 3-letter uppercase ISO currency code (e.g., INR, USD) when present
        if field.value is not None and not re.fullmatch(r"[A-Z]{3}", field.value.strip()):
            raise ValueError(f"currency must be a 3-letter ISO code, got: {field.value}")
        return field