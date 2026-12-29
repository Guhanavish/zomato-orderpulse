"""Sklearn-style FeaturePipeline, memory optimisation, time split, and CLI runner (Section 7)."""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from orderpulse.config import get_settings
from orderpulse.core.logging import get_logger
from orderpulse.data.enrich import EnrichedDataset, build_supporting_tables
from orderpulse.data.loaders import clean_orders_base, load_orders_base
from orderpulse.data.validation import validate_orders_frame
from orderpulse.features.geo import haversine_km
from orderpulse.features.rolling import (
    add_rolling_load_features,
    attach_customer_refund_history,
    attach_rider_ping_features,
)
from orderpulse.features.temporal import add_temporal_features

logger = get_logger(__name__)

EMBEDDING_CAT_COLS: tuple[str, ...] = (
    "restaurant_id",
    "zone_id",
    "rider_id",
    "city",
    "city_type",
    "weather",
    "traffic_density",
    "vehicle_type",
    "cuisine_primary",
    "meal_slot",
)

LOW_CARDINALITY_CAT_COLS: tuple[str, ...] = (
    "restaurant_id",
    "zone_id",
    "rider_id",
    "city",
    "city_type",
    "weather",
    "traffic_density",
    "vehicle_type",
    "order_type",
    "cuisine_primary",
    "meal_slot",
)

NUMERIC_IMPUTE_COLS: tuple[str, ...] = (
    "rider_age",
    "rider_rating",
    "rider_rolling_speed_kmph",
    "rider_ping_age_sec",
    "avg_prep_time_min",
    "kitchen_capacity",
    "restaurant_rating",
)


@dataclass(frozen=True)
class MemoryReport:
    """Before-and-after DataFrame memory statistics."""

    bytes_before: int
    bytes_after: int
    reduction_pct: float


def optimize_memory(df: pd.DataFrame) -> tuple[pd.DataFrame, MemoryReport]:
    """Downcast numeric columns and convert low-cardinality strings to ``category`` (Section 6.4).

    Args:
        df: Feature DataFrame prior to memory optimisation.

    Returns:
        Tuple of ``(optimized_df, MemoryReport)``.
    """
    bytes_before = int(df.memory_usage(deep=True).sum())
    out = df.copy()

    # Ordered categorical for traffic_density (Low < Medium < High < Jam)
    if "traffic_density" in out.columns:
        traffic_cats = ["Low", "Medium", "High", "Jam", "unknown"]
        vals = out["traffic_density"].astype("string").fillna("unknown")
        vals = vals.where(vals.isin(traffic_cats), "unknown")
        out["traffic_density"] = pd.Categorical(vals, categories=traffic_cats, ordered=True)

    for col in LOW_CARDINALITY_CAT_COLS:
        if col in out.columns and col != "traffic_density":
            out[col] = out[col].astype("string").fillna("unknown").astype("category")

    for col in out.columns:
        if col in {"order_id", "customer_id", "kitchen_note"}:
            continue
        series = out[col]
        if pd.api.types.is_bool_dtype(series) or isinstance(series.dtype, pd.CategoricalDtype):
            continue
        if pd.api.types.is_float_dtype(series):
            out[col] = series.astype(np.float32)
        elif pd.api.types.is_integer_dtype(series):
            out[col] = pd.to_numeric(series, downcast="integer")

    bytes_after = int(out.memory_usage(deep=True).sum())
    reduction_pct = round(100.0 * (1.0 - bytes_after / max(bytes_before, 1)), 2)
    report = MemoryReport(
        bytes_before=bytes_before,
        bytes_after=bytes_after,
        reduction_pct=reduction_pct,
    )
    logger.info(
        "Memory optimised: %.2f MB -> %.2f MB (%.2f%% reduction)",
        bytes_before / (1024.0**2),
        bytes_after / (1024.0**2),
        reduction_pct,
    )
    return out, report


def time_based_split(
    df: pd.DataFrame,
    ts_col: str = "order_placed_at",
    train_frac: float = 0.70,
    val_frac: float = 0.15,
) -> pd.DataFrame:
    """Assign chronological ``split`` labels (train / val / test) with zero date overlap (Day 5).

    Orders are grouped by calendar date (IST) so all orders on a given date belong to
    the same split and ``max(train_date) < min(val_date) <= max(val_date) < min(test_date)``.

    Args:
        df: Feature DataFrame containing ``ts_col``.
        ts_col: Timestamp column name.
        train_frac: Target fraction of unique dates for training (default 0.70).
        val_frac: Target fraction of unique dates for validation (default 0.15).

    Returns:
        Copy of ``df`` with categorical ``split`` column (``train``, ``val``, ``test``).
    """
    out = df.copy()
    dates = pd.to_datetime(out[ts_col]).dt.date
    unique_dates = np.sort(dates.unique())
    n_dates = len(unique_dates)
    if n_dates < 3:
        raise ValueError(f"Need at least 3 distinct dates for time-based split, found {n_dates}.")

    train_end = max(1, int(round(n_dates * train_frac)))
    val_end = max(train_end + 1, min(n_dates - 1, int(round(n_dates * (train_frac + val_frac)))))

    train_cutoff = unique_dates[train_end - 1]
    val_cutoff = unique_dates[val_end - 1]

    split_vals = np.where(
        dates <= train_cutoff,
        "train",
        np.where(dates <= val_cutoff, "val", "test"),
    )
    out["split"] = pd.Categorical(split_vals, categories=["train", "val", "test"])
    logger.info(
        "Time-based split assigned across %d unique dates: train<=%s, val<=%s, test>%s",
        n_dates,
        train_cutoff,
        val_cutoff,
        val_cutoff,
    )
    return out


class FeaturePipeline:
    """Sklearn-style fit/transform pipeline for OrderPulse tabular features (Section 6.1).

    - Joins orders, restaurants, prep_logs, rider_pings, and support_tickets.
    - Computes vectorised Haversine distance, temporal/cyclical features, and leak-free
      trailing rolling features (``closed='left'`` and ``merge_asof``).
    - Learns numeric medians per ``(city, weather)`` and embedding vocabularies (with
      index ``0`` reserved for ``<UNK>``) strictly during ``fit()``.
    """

    def __init__(self) -> None:
        self.city_weather_medians_: dict[str, dict[tuple[str, str], float]] = {}
        self.global_medians_: dict[str, float] = {}
        self.vocab_maps_: dict[str, dict[str, int]] = {}
        self.is_fitted_: bool = False

    @staticmethod
    def build_raw_features(enriched: EnrichedDataset) -> pd.DataFrame:
        """Assemble joined, leak-free raw feature table prior to imputation and encoding.

        Args:
            enriched: ``EnrichedDataset`` containing all five linked tables.

        Returns:
            Combined order-level feature DataFrame before fit-dependent imputation.
        """
        df = enriched.orders.copy()

        # 1. Join restaurant attributes
        rest = enriched.restaurants.rename(columns={"rating": "restaurant_rating"})
        df = df.merge(rest, on="restaurant_id", how="left")

        # 2. Join kitchen note from prep_logs (no post-pickup timestamps used as features!)
        prep = enriched.prep_logs[["order_id", "kitchen_note"]].copy()
        df = df.merge(prep, on="order_id", how="left")
        df["kitchen_note"] = df["kitchen_note"].astype("string").fillna("")

        # 3. Vectorised Haversine distance
        df["distance_km"] = haversine_km(
            df["restaurant_lat"].to_numpy(),
            df["restaurant_lon"].to_numpy(),
            df["drop_lat"].to_numpy(),
            df["drop_lon"].to_numpy(),
        ).astype(np.float32)

        # 4. Temporal & cyclical features
        df = add_temporal_features(df, ts_col="order_placed_at")

        # 5. Leak-free rolling load features (closed='left')
        df = add_rolling_load_features(df)

        # 6. Rider rolling speed via backward merge_asof
        df = attach_rider_ping_features(df, enriched.rider_pings, event_time_col="order_placed_at")

        # 7. Historical 30-day customer refund count (closed='left')
        df = attach_customer_refund_history(df, enriched.support_tickets)

        return df

    def fit(self, df: pd.DataFrame) -> FeaturePipeline:
        """Learn ``(city, weather)`` medians and embedding ID maps strictly on training rows.

        Args:
            df: Raw feature DataFrame (typically the ``train`` split).

        Returns:
            Fitted ``FeaturePipeline`` instance.
        """
        city_s = df["city"].astype("string").fillna("unknown")
        weather_s = df["weather"].astype("string").fillna("unknown")
        work = df.copy()
        work["_city_key"] = city_s
        work["_weather_key"] = weather_s

        self.city_weather_medians_ = {}
        self.global_medians_ = {}
        for col in NUMERIC_IMPUTE_COLS:
            if col not in work.columns:
                continue
            global_med = float(work[col].median()) if work[col].notna().any() else 0.0
            self.global_medians_[col] = global_med
            grp = work.groupby(["_city_key", "_weather_key"], observed=True)[col].median().dropna()
            self.city_weather_medians_[col] = {
                (str(key_pair[0]), str(key_pair[1])): float(v)
                for k, v in grp.items()
                for key_pair in [tuple(k) if isinstance(k, tuple) else (k, k)]
            }

        # Embedding maps: reserve index 0 for unknown/unseen IDs (Section 5.8)
        self.vocab_maps_ = {}
        for col in EMBEDDING_CAT_COLS:
            if col not in work.columns:
                continue
            uniques = sorted(
                v
                for v in work[col].astype("string").fillna("unknown").unique().tolist()
                if v != "unknown"
            )
            self.vocab_maps_[col] = {token: idx + 1 for idx, token in enumerate(uniques)}

        self.is_fitted_ = True
        logger.info(
            "Fitted FeaturePipeline: %d imputed numeric cols, %d embedding vocabularies",
            len(self.global_medians_),
            len(self.vocab_maps_),
        )
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply learned imputations and embedding index encodings without leakage.

        Args:
            df: Raw feature DataFrame.

        Returns:
            Imputed and encoded DataFrame (unseen IDs map safely to index ``0``).

        Raises:
            RuntimeError: If called prior to ``fit()``.
        """
        if not self.is_fitted_:
            raise RuntimeError("FeaturePipeline must be fitted before calling transform().")

        out = df.copy()
        city_s = out["city"].astype("string").fillna("unknown")
        weather_s = out["weather"].astype("string").fillna("unknown")
        pair_index = pd.MultiIndex.from_arrays([city_s, weather_s])

        for col, global_med in self.global_medians_.items():
            if col not in out.columns:
                continue
            cw_map = self.city_weather_medians_.get(col, {})
            if cw_map:
                mapped = pair_index.map(dict(cw_map))
                fill_vals = pd.Series(mapped, index=out.index, dtype="float64").fillna(global_med)
            else:
                fill_vals = pd.Series(global_med, index=out.index, dtype="float64")
            out[col] = out[col].astype("float64").fillna(fill_vals).astype(np.float32)

        for col, vocab in self.vocab_maps_.items():
            if col not in out.columns:
                continue
            tokens = out[col].astype("string").fillna("unknown")
            out[col] = tokens
            out[f"{col}_idx"] = tokens.map(vocab).fillna(0).astype(np.int32)

        return out

    def save_vocab_metadata(self, path: Path) -> None:
        """Persist vocabulary sizes and imputation medians for Day 2 PyTorch training.

        Args:
            path: Destination JSON file path.
        """
        payload: dict[str, Any] = {
            "vocab_sizes": {col: len(vocab) + 1 for col, vocab in self.vocab_maps_.items()},
            "global_medians": self.global_medians_,
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _save_frame(df: pd.DataFrame, parquet_path: Path) -> Path:
    """Save DataFrame to Parquet (CSV fallback only if pyarrow/fastparquet is absent)."""
    parquet_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        df.to_parquet(parquet_path, index=False)
        return parquet_path
    except ImportError:
        csv_fallback = parquet_path.with_suffix(".csv")
        logger.warning("Parquet engine unavailable; writing CSV fallback to %s", csv_fallback)
        df.to_csv(csv_fallback, index=False)
        return csv_fallback


def generate_synthetic_orders_base(n_rows: int = 2000, seed: int = 42) -> pd.DataFrame:
    """Generate a realistic Kaggle-format raw DataFrame for smoke/unit testing without Kaggle CSV.

    Includes authentic Kaggle quirks: ``"NaN "``, ``"Metropolitian"``, ``"(min) 24"``,
    ``"conditions Sunny"``, midnight rollovers, and a few negative/zero coordinates.

    Args:
        n_rows: Number of synthetic raw rows to generate.
        seed: Deterministic random seed.

    Returns:
        DataFrame matching the exact 20 columns of ``orders_base.csv``.
    """
    rng = np.random.default_rng(seed)
    cities = [
        ("BAN", 12.97, 77.59),
        ("MUM", 19.07, 72.88),
        ("DEL", 28.61, 77.21),
        ("HYD", 17.38, 78.48),
    ]
    city_pick = rng.integers(0, len(cities), size=n_rows)
    codes = np.asarray([c[0] for c in cities])[city_pick]
    base_lats = np.asarray([c[1] for c in cities])[city_pick]
    base_lons = np.asarray([c[2] for c in cities])[city_pick]

    # 30 calendar days across Jun-Jul (includes monsoon months)
    day_offsets = rng.integers(0, 30, size=n_rows)
    dates = pd.Timestamp("2024-06-15") + pd.to_timedelta(day_offsets, unit="D")
    hours = rng.integers(8, 24, size=n_rows)
    mins = rng.integers(0, 60, size=n_rows)
    prep_mins = rng.integers(5, 22, size=n_rows)

    placed_dt = dates + pd.to_timedelta(hours, unit="h") + pd.to_timedelta(mins, unit="m")
    picked_dt = placed_dt + pd.to_timedelta(prep_mins, unit="m")

    # Snap restaurant coords to ~60 realistic clusters so rolling kitchen load is non-trivial
    n_rest_clusters = max(10, n_rows // 35)
    rest_offsets_lat = rng.uniform(-0.08, 0.08, size=n_rest_clusters)
    rest_offsets_lon = rng.uniform(-0.08, 0.08, size=n_rest_clusters)
    r_idx = rng.integers(0, n_rest_clusters, size=n_rows)
    rest_lat = np.round(base_lats + rest_offsets_lat[r_idx], 4)
    rest_lon = np.round(base_lons + rest_offsets_lon[r_idx], 4)
    drop_lat = np.round(rest_lat + rng.uniform(-0.05, 0.05, size=n_rows), 4)
    drop_lon = np.round(rest_lon + rng.uniform(-0.05, 0.05, size=n_rows), 4)

    # Inject a few negative (repairable) and zero (droppable) coords
    if n_rows >= 50:
        rest_lat[0] = -abs(rest_lat[0])
        rest_lat[1] = 0.0
        rest_lon[1] = 0.0

    weather_pool = np.asarray(
        [
            "conditions Sunny",
            "conditions Cloudy",
            "conditions Windy",
            "conditions Fog",
            "conditions Stormy",
            "conditions Sandstorms",
            "conditions NaN",
        ]
    )
    traffic_pool = np.asarray(["Low ", "Medium ", "High ", "Jam ", "NaN "])
    veh_pool = np.asarray(["motorcycle ", "scooter ", "electric_scooter ", "bicycle "])
    city_type_pool = np.asarray(["Metropolitian ", "Urban ", "Semi-Urban ", "NaN "])
    order_type_pool = np.asarray(["Meal ", "Snack ", "Drinks ", "Buffet "])

    weather = weather_pool[
        rng.choice(len(weather_pool), size=n_rows, p=[0.20, 0.18, 0.15, 0.15, 0.16, 0.14, 0.02])
    ]
    traffic = traffic_pool[
        rng.choice(len(traffic_pool), size=n_rows, p=[0.22, 0.28, 0.24, 0.24, 0.02])
    ]
    festival = np.where(rng.random(n_rows) < 0.08, "Yes ", "No ")
    mult_del = rng.choice(
        ["0", "1", "2", "3", "NaN "], size=n_rows, p=[0.35, 0.45, 0.14, 0.04, 0.02]
    )

    dist = haversine_km(np.abs(rest_lat), np.abs(rest_lon), drop_lat, drop_lon)
    storm_add = np.where(weather == "conditions Stormy", 9.0, 0.0)
    jam_add = np.where(traffic == "Jam ", 10.0, 0.0)
    fest_add = np.where(festival == "Yes ", 8.0, 0.0)
    time_taken = np.clip(
        np.round(
            12.0 + 2.4 * dist + storm_add + jam_add + fest_add + rng.normal(0.0, 4.0, size=n_rows)
        ),
        10.0,
        75.0,
    ).astype(int)

    rider_nums = rng.integers(1, max(15, n_rows // 20), size=n_rows)
    rider_ids = [f"{c}RES{num:02d}DEL01" for c, num in zip(codes, rider_nums, strict=False)]

    return pd.DataFrame(
        {
            "ID": [f"0x{i:06x}" for i in range(n_rows)],
            "Delivery_person_ID": rider_ids,
            "Delivery_person_Age": np.where(
                rng.random(n_rows) < 0.03, "NaN ", rng.integers(20, 42, size=n_rows).astype(str)
            ),
            "Delivery_person_Ratings": np.where(
                rng.random(n_rows) < 0.03,
                "NaN ",
                np.round(rng.uniform(3.8, 5.0, size=n_rows), 1).astype(str),
            ),
            "Restaurant_latitude": rest_lat,
            "Restaurant_longitude": rest_lon,
            "Delivery_location_latitude": drop_lat,
            "Delivery_location_longitude": drop_lon,
            "Order_Date": placed_dt.strftime("%d-%m-%Y"),
            "Time_Orderd": placed_dt.strftime("%H:%M:%S"),
            "Time_Order_picked": picked_dt.strftime("%H:%M:%S"),
            "Weatherconditions": weather,
            "Road_traffic_density": traffic,
            "Vehicle_condition": rng.integers(0, 3, size=n_rows),
            "Type_of_order": order_type_pool[rng.integers(0, len(order_type_pool), size=n_rows)],
            "Type_of_vehicle": veh_pool[rng.integers(0, len(veh_pool), size=n_rows)],
            "multiple_deliveries": mult_del,
            "Festival": festival,
            "City": city_type_pool[
                rng.choice(len(city_type_pool), size=n_rows, p=[0.62, 0.28, 0.08, 0.02])
            ],
            "Time_taken(min)": [f"(min) {t}" for t in time_taken],
        }
    )


def run_feature_pipeline(
    raw_orders_path: str | Path | None = None,
    processed_dir: str | Path | None = None,
    seed: int = 42,
    raw_df_override: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Run the full Week 1 data cleaning, enrichment, feature, and memory pipeline.

    Args:
        raw_orders_path: Optional path to ``data/raw/orders_base.csv``.
        processed_dir: Optional output directory for ``features.parquet`` and ``tickets.parquet``.
        seed: Random seed (default 42).
        raw_df_override: Optional raw DataFrame (used in unit tests or ``--synthetic`` mode).

    Returns:
        Summary dictionary with row counts, memory reduction %, runtime, and split sizes.
    """
    started = time.perf_counter()
    settings = get_settings()
    out_dir = Path(processed_dir) if processed_dir is not None else settings.processed_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load & clean base orders
    if raw_df_override is not None:
        cleaned = clean_orders_base(raw_df_override)
    else:
        src_path = (
            Path(raw_orders_path) if raw_orders_path is not None else settings.raw_orders_path
        )
        cleaned = load_orders_base(src_path)

    # 2. Enrich supporting tables (seeded & vectorised)
    enriched = build_supporting_tables(cleaned, seed=seed)
    validate_orders_frame(enriched.orders, raise_on_error=True)

    # 3. Build raw leak-free features + chronological train/val/test split
    raw_features = FeaturePipeline.build_raw_features(enriched)
    raw_features = time_based_split(raw_features, ts_col="order_placed_at")

    # 4. Fit FeaturePipeline strictly on train split, transform all rows (zero leakage)
    pipeline = FeaturePipeline().fit(raw_features.loc[raw_features["split"] == "train"])
    transformed = pipeline.transform(raw_features)

    # Capture unoptimised object/float64 memory baseline before downcasting
    baseline_df = transformed.copy()
    for col in baseline_df.columns:
        if pd.api.types.is_string_dtype(baseline_df[col]) or isinstance(
            baseline_df[col].dtype, pd.CategoricalDtype
        ):
            baseline_df[col] = baseline_df[col].astype("object")
        elif pd.api.types.is_float_dtype(baseline_df[col]):
            baseline_df[col] = baseline_df[col].astype(np.float64)
        elif pd.api.types.is_integer_dtype(baseline_df[col]):
            baseline_df[col] = baseline_df[col].astype(np.int64)
    bytes_before = int(baseline_df.memory_usage(deep=True).sum())

    optimized, _ = optimize_memory(transformed)
    bytes_after = int(optimized.memory_usage(deep=True).sum())
    reduction_pct = round(100.0 * (1.0 - bytes_after / max(bytes_before, 1)), 2)

    # 5. Persist processed tables & pipeline vocabulary metadata
    features_path = _save_frame(optimized, out_dir / "features.parquet")
    tickets_path = _save_frame(enriched.support_tickets, out_dir / "tickets.parquet")
    _save_frame(enriched.restaurants, out_dir / "restaurants.parquet")
    _save_frame(enriched.prep_logs, out_dir / "prep_logs.parquet")
    _save_frame(enriched.rider_pings, out_dir / "rider_pings.parquet")
    pipeline.save_vocab_metadata(out_dir / "feature_vocab.json")

    elapsed_sec = round(time.perf_counter() - started, 2)
    split_counts = {str(k): int(v) for k, v in optimized["split"].value_counts().items()}
    summary: dict[str, Any] = {
        "rows": len(optimized),
        "tickets": len(enriched.support_tickets),
        "restaurants": len(enriched.restaurants),
        "rider_pings": len(enriched.rider_pings),
        "sla_breach_rate": round(float(optimized["sla_breach"].mean()), 4),
        "refund_claimed_rate": round(float(optimized["refund_claimed"].mean()), 4),
        "memory_before_mb": round(bytes_before / (1024.0**2), 2),
        "memory_after_mb": round(bytes_after / (1024.0**2), 2),
        "memory_reduction_pct": reduction_pct,
        "split_counts": split_counts,
        "elapsed_seconds": elapsed_sec,
        "features_path": str(features_path),
        "tickets_path": str(tickets_path),
    }
    (out_dir / "pipeline_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    logger.info(
        "Week 1 pipeline completed in %.2fs | rows=%d | mem=%.2f->%.2f MB (%.1f%% saved) | "
        "breach=%.2f%%",
        elapsed_sec,
        len(optimized),
        summary["memory_before_mb"],
        summary["memory_after_mb"],
        reduction_pct,
        100.0 * summary["sla_breach_rate"],
    )
    return summary


def main() -> None:
    """CLI entrypoint for ``python -m orderpulse.features.pipeline``."""
    parser = argparse.ArgumentParser(description="Run OrderPulse Week 1 Data & Feature Pipeline.")
    parser.add_argument(
        "--raw",
        type=str,
        default=None,
        help="Path to Kaggle orders_base.csv (defaults to data/raw/orders_base.csv).",
    )
    parser.add_argument(
        "--out",
        type=str,
        default=None,
        help="Output directory for processed tables (defaults to data/processed/).",
    )
    parser.add_argument(
        "--synthetic",
        type=int,
        default=0,
        help="If > 0, run on N synthetic Kaggle-schema rows instead of raw CSV.",
    )
    args = parser.parse_args()

    raw_override = (
        generate_synthetic_orders_base(n_rows=args.synthetic, seed=42)
        if args.synthetic > 0
        else None
    )
    run_feature_pipeline(
        raw_orders_path=args.raw,
        processed_dir=args.out,
        seed=42,
        raw_df_override=raw_override,
    )


if __name__ == "__main__":
    main()
