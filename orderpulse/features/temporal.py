"""Vectorised temporal, cyclical, meal-slot, and IPL match-window features (Section 7)."""

from __future__ import annotations

import numpy as np
import pandas as pd


def add_temporal_features(df: pd.DataFrame, ts_col: str = "order_placed_at") -> pd.DataFrame:
    """Add calendar, cyclical hour, meal-slot, monsoon, and IPL match-window flags.

    All computations are purely point-in-time on ``ts_col`` (zero future leakage).

    Args:
        df: Orders DataFrame containing timezone-aware or naive datetime ``ts_col``.
        ts_col: Timestamp column name (default ``order_placed_at``).

    Returns:
        Copy of ``df`` with temporal feature columns appended.
    """
    out = df.copy()
    ts = pd.to_datetime(out[ts_col])

    hour = ts.dt.hour.astype(np.int8)
    minute = ts.dt.minute.astype(np.int8)
    hour_float = hour.astype(np.float32) + minute.astype(np.float32) / np.float32(60.0)

    out["order_hour"] = hour
    out["day_of_week"] = ts.dt.dayofweek.astype(np.int8)
    out["is_weekend"] = (out["day_of_week"] >= 5).astype(np.int8)

    # IPL match nights peak window: 19:30 - 23:30 IST (Section 4.5)
    out["is_match_window"] = ((hour_float >= 19.5) & (hour_float <= 23.5)).astype(np.int8)

    # Monsoon months (Jun - Sep)
    out["is_monsoon_month"] = ts.dt.month.isin([6, 7, 8, 9]).astype(np.int8)

    # Meal slot via vectorised np.select
    conditions = [
        (hour >= 6) & (hour < 11),
        (hour >= 11) & (hour < 16),
        (hour >= 16) & (hour < 19),
        (hour >= 19) & (hour < 23),
    ]
    choices = ["breakfast", "lunch", "snacks", "dinner"]
    out["meal_slot"] = pd.Series(
        np.select(conditions, choices, default="late_night"),
        index=out.index,
        dtype="string",
    )

    # Cyclical hour encoding (sin / cos)
    radians = np.float32(2.0 * np.pi) * (hour_float / np.float32(24.0))
    out["hour_sin"] = np.sin(radians).astype(np.float32)
    out["hour_cos"] = np.cos(radians).astype(np.float32)

    return out
