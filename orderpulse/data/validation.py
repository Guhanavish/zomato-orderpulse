"""Pydantic v2 row and DataFrame validation checks for OrderPulse tables (Section 6.1)."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, field_validator

from orderpulse.core.logging import get_logger
from orderpulse.data.loaders import INDIA_LAT_MAX, INDIA_LAT_MIN, INDIA_LON_MAX, INDIA_LON_MIN

logger = get_logger(__name__)

ORDER_ID_PATTERN = re.compile(r"^ZMT-[A-Z]{2,4}-\d{8}-\d{6}$")
CUSTOMER_ID_PATTERN = re.compile(r"^CUS-\d{8}$")


class DataValidationError(ValueError):
    """Raised when automated schema, range, or integrity checks fail."""


class OrderRowSchema(BaseModel):
    """Strict Pydantic v2 contract for an enriched order row."""

    model_config = ConfigDict(extra="ignore", frozen=True)

    order_id: str
    customer_id: str
    restaurant_lat: float = Field(ge=INDIA_LAT_MIN, le=INDIA_LAT_MAX)
    restaurant_lon: float = Field(ge=INDIA_LON_MIN, le=INDIA_LON_MAX)
    drop_lat: float = Field(ge=INDIA_LAT_MIN, le=INDIA_LAT_MAX)
    drop_lon: float = Field(ge=INDIA_LON_MIN, le=INDIA_LON_MAX)
    multiple_deliveries: int = Field(ge=0, le=3)
    order_value_inr: float = Field(gt=0.0, le=20_000.0)
    promised_eta_min: int = Field(ge=20, le=55)
    actual_delivery_min: int = Field(gt=0, le=240)

    @field_validator("order_id")
    @classmethod
    def check_order_id(cls, value: str) -> str:
        """Verify ``ZMT-{CITY}-{YYYYMMDD}-{6 digits}`` format."""
        if not ORDER_ID_PATTERN.fullmatch(value):
            raise ValueError(f"Invalid order_id format: {value}")
        return value

    @field_validator("customer_id")
    @classmethod
    def check_customer_id(cls, value: str) -> str:
        """Verify ``CUS-{8 digits}`` format."""
        if not CUSTOMER_ID_PATTERN.fullmatch(value):
            raise ValueError(f"Invalid customer_id format: {value}")
        return value


@dataclass(frozen=True)
class ValidationSummary:
    """Structured output of automated DataFrame validation checks."""

    passed: bool
    row_count: int
    errors: list[str] = field(default_factory=list)


def validate_orders_frame(
    df: pd.DataFrame,
    sample_rows: int = 25,
    raise_on_error: bool = True,
) -> ValidationSummary:
    """Validate enriched ``orders`` DataFrame schema, ranges, and temporal ordering.

    Uses vectorised column checks across the full frame plus Pydantic v2 schema checks
    on a deterministic slice of rows (avoiding row-wise loops over >1k rows).

    Args:
        df: Enriched ``orders`` DataFrame.
        sample_rows: Number of rows checked with ``OrderRowSchema`` (max 100).
        raise_on_error: Raise ``DataValidationError`` if any check fails.

    Returns:
        ``ValidationSummary`` indicating pass/fail and any error messages.

    Raises:
        DataValidationError: If ``raise_on_error`` is True and validation fails.
    """
    errors: list[str] = []
    required_cols = [
        "order_id",
        "customer_id",
        "restaurant_id",
        "zone_id",
        "rider_id",
        "city",
        "city_type",
        "order_placed_at",
        "picked_up_at",
        "restaurant_lat",
        "restaurant_lon",
        "drop_lat",
        "drop_lon",
        "weather",
        "traffic_density",
        "vehicle_type",
        "multiple_deliveries",
        "is_festival",
        "order_value_inr",
        "promised_eta_min",
        "actual_delivery_min",
        "delay_min",
        "sla_breach",
    ]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        errors.append(f"Missing required columns: {', '.join(missing)}")
    if df.empty:
        errors.append("Orders DataFrame is empty.")

    if not errors:
        if df["order_id"].duplicated().any():
            errors.append("Duplicate order_id values detected.")
        if (df["picked_up_at"] < df["order_placed_at"]).any():
            errors.append("Found rows where picked_up_at precedes order_placed_at.")
        if not df["restaurant_lat"].between(INDIA_LAT_MIN, INDIA_LAT_MAX).all():
            errors.append("Restaurant latitudes outside India bounding box.")
        if not df["drop_lon"].between(INDIA_LON_MIN, INDIA_LON_MAX).all():
            errors.append("Drop longitudes outside India bounding box.")
        if not df["promised_eta_min"].between(20, 55).all():
            errors.append("promised_eta_min outside [20, 55] bounds.")
        if (df["order_value_inr"] <= 0).any():
            errors.append("Found non-positive order_value_inr.")
        if not df["sla_breach"].isin([0, 1]).all():
            errors.append("sla_breach must be binary {0, 1}.")

        # Sample Pydantic v2 validation on up to 100 rows
        n_check = min(len(df), max(1, min(sample_rows, 100)))
        sample_records = df.iloc[:n_check].to_dict(orient="records")
        for idx, rec in enumerate(sample_records):
            try:
                OrderRowSchema.model_validate(rec)
            except Exception as exc:
                errors.append(f"Row {idx} failed Pydantic schema check: {exc}")
                break

    passed = len(errors) == 0
    if not passed:
        for err in errors:
            logger.error("Order validation failure: %s", err)
        if raise_on_error:
            raise DataValidationError(" | ".join(errors))
    else:
        logger.info("Order validation passed for %d rows", len(df))

    return ValidationSummary(passed=passed, row_count=len(df), errors=errors)
