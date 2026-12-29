"""Leak-free rolling time windows (closed='left') and merge_asof rider telemetry (Section 6.4)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from orderpulse.core.logging import get_logger
from orderpulse.features.geo import haversine_km

logger = get_logger(__name__)


def add_rolling_load_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute strictly historical trailing kitchen load and zone congestion features.

    Uses time-based ``rolling(..., closed='left')`` on ``order_placed_at`` so the
    current order and any future orders are strictly excluded (zero target leakage):
        - ``kitchen_load_30m``: trailing 30-min order count per ``restaurant_id``
        - ``zone_order_density_60m``: trailing 60-min order count per ``zone_id``

    Args:
        df: Orders DataFrame containing ``order_id``, ``restaurant_id``, ``zone_id``,
            and ``order_placed_at``.

    Returns:
        Copy of ``df`` with ``kitchen_load_30m`` and ``zone_order_density_60m`` appended.
    """
    out = df.copy()
    out["_orig_idx"] = np.arange(len(out), dtype=np.int64)
    sorted_df = out.sort_values(["order_placed_at", "_orig_idx"], kind="mergesort")

    indexed = sorted_df.set_index("order_placed_at")

    # Trailing 30-minute kitchen load per restaurant (strictly before current timestamp)
    kitchen_load = (
        indexed.groupby("restaurant_id", observed=True)["order_id"]
        .rolling("30min", closed="left")
        .count()
    )
    # Trailing 60-minute zone order density per zone (strictly before current timestamp)
    zone_density = (
        indexed.groupby("zone_id", observed=True)["order_id"]
        .rolling("60min", closed="left")
        .count()
    )

    sorted_df["kitchen_load_30m"] = kitchen_load.droplevel(0).fillna(0.0).to_numpy(dtype=np.float32)
    sorted_df["zone_order_density_60m"] = (
        zone_density.droplevel(0).fillna(0.0).to_numpy(dtype=np.float32)
    )

    restored = (
        sorted_df.sort_values("_orig_idx", kind="mergesort")
        .drop(columns=["_orig_idx"])
        .reset_index(drop=True)
    )
    return restored


def filter_gps_jump_outliers(rider_pings: pd.DataFrame, max_jump_km: float = 2.0) -> pd.DataFrame:
    """Remove GPS jitter jump outliers (>2 km within 30s) before speed aggregation (Section 4.2).

    Args:
        rider_pings: Raw rider ping table with ``order_id``, ``ping_ts``, ``lat``, ``lon``.
        max_jump_km: Maximum plausible displacement within 30 seconds.

    Returns:
        Filtered copy of ``rider_pings`` excluding implausible GPS jumps.
    """
    if rider_pings.empty:
        return rider_pings.copy()

    pings = rider_pings.sort_values(["order_id", "ping_ts"], kind="mergesort").reset_index(
        drop=True
    )
    prev_order = pings["order_id"].shift(1)
    same_order = pings["order_id"] == prev_order

    dt_sec = (pings["ping_ts"] - pings["ping_ts"].shift(1)).dt.total_seconds().fillna(9999.0)
    step_km = haversine_km(
        pings["lat"].shift(1).fillna(pings["lat"]).to_numpy(),
        pings["lon"].shift(1).fillna(pings["lon"]).to_numpy(),
        pings["lat"].to_numpy(),
        pings["lon"].to_numpy(),
    )
    is_jump = same_order & (dt_sec <= 35.0) & (step_km > max_jump_km)
    if is_jump.any():
        logger.info(
            "Filtered %d GPS jump outlier pings (>%.1f km)", int(is_jump.sum()), max_jump_km
        )
    filtered: pd.DataFrame = pings.loc[~is_jump].reset_index(drop=True)
    return filtered


def attach_rider_ping_features(
    orders_df: pd.DataFrame,
    rider_pings: pd.DataFrame,
    event_time_col: str = "order_placed_at",
) -> pd.DataFrame:
    """Attach trailing rider speed and ping staleness strictly before ``event_time_col``
    via ``merge_asof``.

    Uses ``pd.merge_asof(..., direction='backward', allow_exact_matches=False)`` per
    ``rider_id`` so only pings recorded strictly prior to the order event time are used.

    Args:
        orders_df: Orders DataFrame containing ``rider_id`` and ``event_time_col``.
        rider_pings: Rider GPS ping table with ``rider_id``, ``ping_ts``, ``speed_kmph``.
        event_time_col: Point-in-time timestamp column on ``orders_df``.

    Returns:
        Copy of ``orders_df`` with ``rider_rolling_speed_kmph`` and ``rider_ping_age_sec``.
    """
    out = orders_df.copy()
    if rider_pings.empty:
        out["rider_rolling_speed_kmph"] = np.float32(np.nan)
        out["rider_ping_age_sec"] = np.float32(np.nan)
        return out

    clean_pings = filter_gps_jump_outliers(rider_pings)
    clean_pings = clean_pings.sort_values("ping_ts", kind="mergesort").reset_index(drop=True)
    clean_pings["rider_key"] = clean_pings["rider_id"].astype("string")

    # Compute trailing rolling mean speed over last 30 min per rider (strictly historical)
    pings_indexed = clean_pings.set_index("ping_ts")
    rolling_spd = (
        pings_indexed.groupby("rider_key", observed=True)["speed_kmph"]
        .rolling("30min", closed="both")
        .mean()
        .droplevel(0)
        .to_numpy(dtype=np.float32)
    )
    clean_pings["rider_rolling_speed_kmph"] = rolling_spd

    out["_orig_idx"] = np.arange(len(out), dtype=np.int64)
    out["rider_key"] = out["rider_id"].astype("string")

    left = out.sort_values(event_time_col, kind="mergesort")
    right = clean_pings[["rider_key", "ping_ts", "rider_rolling_speed_kmph"]].sort_values(
        "ping_ts", kind="mergesort"
    )

    merged = pd.merge_asof(
        left,
        right,
        left_on=event_time_col,
        right_on="ping_ts",
        by="rider_key",
        direction="backward",
        allow_exact_matches=False,
        tolerance=pd.Timedelta(hours=2),
    )

    age_sec = (merged[event_time_col] - merged["ping_ts"]).dt.total_seconds()
    merged["rider_ping_age_sec"] = age_sec.astype("float32")
    merged["rider_rolling_speed_kmph"] = merged["rider_rolling_speed_kmph"].astype("float32")

    restored = (
        merged.sort_values("_orig_idx", kind="mergesort")
        .drop(columns=["_orig_idx", "rider_key", "ping_ts"])
        .reset_index(drop=True)
    )
    return restored


def attach_customer_refund_history(
    orders_df: pd.DataFrame,
    support_tickets: pd.DataFrame,
) -> pd.DataFrame:
    """Compute strictly historical 30-day refund ticket count per customer (``refund_count_30d``).

    Combines historical credit/refund tickets with order timestamps and evaluates a
    time-based ``rolling('30D', closed='left')`` sum per ``customer_id`` so only refund
    tickets created strictly before ``order_placed_at`` are counted (zero leakage).

    Args:
        orders_df: Orders DataFrame with ``customer_id`` and ``order_placed_at``.
        support_tickets: Support tickets DataFrame with ``customer_id``, ``created_at``,
            and ``resolution``.

    Returns:
        Copy of ``orders_df`` with integer ``refund_count_30d`` column appended.
    """
    out = orders_df.copy()
    if support_tickets.empty:
        out["refund_count_30d"] = np.int16(0)
        return out

    refund_tickets = support_tickets.loc[
        support_tickets["resolution"].isin(["credit", "refund"]),
        ["customer_id", "created_at"],
    ].copy()
    if refund_tickets.empty:
        out["refund_count_30d"] = np.int16(0)
        return out

    n_orders = len(out)
    order_events = pd.DataFrame(
        {
            "customer_id": out["customer_id"].astype("string"),
            "event_ts": pd.to_datetime(out["order_placed_at"]),
            "is_refund_event": np.zeros(n_orders, dtype=np.float32),
            "order_pos": np.arange(n_orders, dtype=np.int64),
        }
    )
    ticket_events = pd.DataFrame(
        {
            "customer_id": refund_tickets["customer_id"].astype("string"),
            "event_ts": pd.to_datetime(refund_tickets["created_at"]),
            "is_refund_event": np.ones(len(refund_tickets), dtype=np.float32),
            "order_pos": np.full(len(refund_tickets), -1, dtype=np.int64),
        }
    )

    combined = pd.concat([order_events, ticket_events], ignore_index=True)
    # Sort so that at identical timestamps, order rows appear before ticket rows
    # (closed='left' excludes both)
    combined = combined.sort_values(
        ["customer_id", "event_ts", "is_refund_event"], kind="mergesort"
    ).reset_index(drop=True)

    indexed = combined.set_index("event_ts")
    rolling_refunds = (
        indexed.groupby("customer_id", observed=True)["is_refund_event"]
        .rolling("30D", closed="left")
        .sum()
        .droplevel(0)
        .fillna(0.0)
        .to_numpy(dtype=np.int16)
    )
    combined["refund_count_30d"] = rolling_refunds

    order_counts = (
        combined.loc[combined["order_pos"] >= 0, ["order_pos", "refund_count_30d"]]
        .sort_values("order_pos", kind="mergesort")["refund_count_30d"]
        .to_numpy(dtype=np.int16)
    )
    out["refund_count_30d"] = order_counts
    return out
