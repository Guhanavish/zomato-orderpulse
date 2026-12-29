"""Typed raw dataset loaders, core cleaning rules, and chunked generators (Sections 4 & 6.2)."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pandas as pd

from orderpulse.core.logging import get_logger

logger = get_logger(__name__)

# India geographic bounding box for coordinate repair (Section 4.5)
INDIA_LAT_MIN: float = 6.0
INDIA_LAT_MAX: float = 38.0
INDIA_LON_MIN: float = 68.0
INDIA_LON_MAX: float = 98.0

# Mapping of Delivery_person_ID city prefix codes in Gaurav Malik dataset to Indian cities
CITY_CODE_MAP: dict[str, str] = {
    "BAN": "Bengaluru",
    "BLR": "Bengaluru",
    "MUM": "Mumbai",
    "BOM": "Mumbai",
    "DEL": "Delhi NCR",
    "HYD": "Hyderabad",
    "PUN": "Pune",
    "CHE": "Chennai",
    "KOL": "Kolkata",
    "JAP": "Jaipur",
    "JAI": "Jaipur",
    "IND": "Indore",
    "COI": "Coimbatore",
    "MYR": "Mysuru",
    "MYS": "Mysuru",
    "SUR": "Surat",
    "VAD": "Vadodara",
    "RNC": "Ranchi",
    "LKO": "Lucknow",
    "GOA": "Goa",
    "KOC": "Kochi",
    "AGR": "Agra",
    "DEH": "Dehradun",
    "ALH": "Prayagraj",
    "AUR": "Aurangabad",
    "BHP": "Bhopal",
    "KNB": "Kanpur",
    "LUD": "Ludhiana",
    "PUD": "Puducherry",
}

CITY_SHORT_CODE: dict[str, str] = {
    "Bengaluru": "BLR",
    "Mumbai": "MUM",
    "Delhi NCR": "DEL",
    "Hyderabad": "HYD",
    "Pune": "PUN",
    "Chennai": "CHE",
    "Kolkata": "KOL",
    "Jaipur": "JAI",
    "Indore": "IND",
    "Coimbatore": "COI",
    "Mysuru": "MYS",
    "Surat": "SUR",
    "Vadodara": "VAD",
    "Ranchi": "RNC",
    "Lucknow": "LKO",
    "Goa": "GOA",
    "Kochi": "KOC",
}

STRING_NULL_TOKENS: frozenset[str] = frozenset(
    {"", "nan", "none", "null", "na", "n/a", "conditions nan"}
)


def _strip_and_null(series: pd.Series) -> pd.Series:
    """Strip whitespace and replace stringified nulls (e.g. ``'NaN '``) with ``pd.NA``."""
    cleaned = series.astype("string").str.strip()
    lowered = cleaned.str.lower()
    return cleaned.mask(lowered.isin(STRING_NULL_TOKENS), pd.NA)


def clean_orders_base(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Clean raw Kaggle Food Delivery records into standardized typed order fields.

    Handles all documented Section 4.2 & 4.5 edge cases strictly via vectorised ops:
        - Strips strings and converts ``"NaN "`` tokens into true nulls.
        - Fixes ``"Metropolitian"`` -> ``"Metropolitan"`` typo.
        - Parses ``Order_Date`` + ``Time_Orderd`` / ``Time_Order_picked`` in ``Asia/Kolkata``
          and adds one day whenever pickup rolls past midnight (``picked_up_at < order_placed_at``).
        - Repairs negative coordinates via ``abs()`` when they land inside India's bounding box;
          drops irreparable zero or out-of-bounds coordinates.
        - Parses ``"(min) 24"`` delivery times and ``"conditions Sunny"`` weather tags.

    Args:
        raw_df: Raw DataFrame read from ``data/raw/orders_base.csv``.

    Returns:
        Cleaned, chronologically ordered DataFrame ready for enrichment and feature engineering.
    """
    df = raw_df.copy()
    df.columns = [str(col).strip() for col in df.columns]

    # 1. Strip string nulls on object/string columns
    for col in df.columns:
        if pd.api.types.is_object_dtype(df[col]) or pd.api.types.is_string_dtype(df[col]):
            df[col] = _strip_and_null(df[col])

    # 2. Repair coordinates (abs if inside India bbox, else drop)
    coord_map = {
        "Restaurant_latitude": "restaurant_lat",
        "Restaurant_longitude": "restaurant_lon",
        "Delivery_location_latitude": "drop_lat",
        "Delivery_location_longitude": "drop_lon",
    }
    for src_col, dst_col in coord_map.items():
        if src_col in df.columns:
            vals = pd.to_numeric(df[src_col], errors="coerce")
        elif dst_col in df.columns:
            vals = pd.to_numeric(df[dst_col], errors="coerce")
        else:
            raise ValueError(f"Missing required coordinate column: {src_col}")
        df[dst_col] = vals.abs().astype("float32")

    valid_coords = (
        df["restaurant_lat"].between(INDIA_LAT_MIN, INDIA_LAT_MAX)
        & df["restaurant_lon"].between(INDIA_LON_MIN, INDIA_LON_MAX)
        & df["drop_lat"].between(INDIA_LAT_MIN, INDIA_LAT_MAX)
        & df["drop_lon"].between(INDIA_LON_MIN, INDIA_LON_MAX)
    )
    dropped_coords = int((~valid_coords).sum())
    if dropped_coords > 0:
        logger.info(
            "Dropped %d rows with irreparable zero/out-of-India coordinates", dropped_coords
        )
    df = df.loc[valid_coords].copy()

    # 3. Parse timestamps + midnight roll-over fix (Asia/Kolkata)
    if "order_placed_at" in df.columns and "picked_up_at" in df.columns:
        placed = pd.to_datetime(df["order_placed_at"], errors="coerce")
        picked = pd.to_datetime(df["picked_up_at"], errors="coerce")
    else:
        date_str = df["Order_Date"].astype("string").str.strip()
        ord_time = df["Time_Orderd"].astype("string").str.strip()
        pick_time = df["Time_Order_picked"].astype("string").str.strip()

        placed = pd.to_datetime(
            date_str + " " + ord_time, format="%d-%m-%Y %H:%M:%S", errors="coerce"
        )
        # Fallback parser if timestamps use ISO or HH:MM format
        missing_placed = placed.isna() & date_str.notna() & ord_time.notna()
        if missing_placed.any():
            placed.loc[missing_placed] = pd.to_datetime(
                date_str.loc[missing_placed] + " " + ord_time.loc[missing_placed],
                dayfirst=True,
                errors="coerce",
            )

        picked = pd.to_datetime(
            date_str + " " + pick_time, format="%d-%m-%Y %H:%M:%S", errors="coerce"
        )
        missing_picked = picked.isna() & date_str.notna() & pick_time.notna()
        if missing_picked.any():
            picked.loc[missing_picked] = pd.to_datetime(
                date_str.loc[missing_picked] + " " + pick_time.loc[missing_picked],
                dayfirst=True,
                errors="coerce",
            )

    valid_ts = placed.notna() & picked.notna()
    dropped_ts = int((~valid_ts).sum())
    if dropped_ts > 0:
        logger.info("Dropped %d rows with unparseable order/pickup timestamps", dropped_ts)
    df = df.loc[valid_ts].copy()
    placed = placed.loc[valid_ts]
    picked = picked.loc[valid_ts]

    # Midnight rollover: e.g. placed at 23:52, picked up at 00:05 -> add 1 day
    rollover_mask = picked < placed
    if rollover_mask.any():
        logger.info("Fixed %d midnight rollover pickup timestamps", int(rollover_mask.sum()))
        picked = picked.where(~rollover_mask, picked + pd.Timedelta(days=1))

    if placed.dt.tz is None:
        placed = placed.dt.tz_localize("Asia/Kolkata")
    else:
        placed = placed.dt.tz_convert("Asia/Kolkata")
    if picked.dt.tz is None:
        picked = picked.dt.tz_localize("Asia/Kolkata")
    else:
        picked = picked.dt.tz_convert("Asia/Kolkata")

    df["order_placed_at"] = placed
    df["picked_up_at"] = picked

    # 4. Rider, city, and categorical cleanup
    rider_col = "Delivery_person_ID" if "Delivery_person_ID" in df.columns else "rider_id"
    df["rider_id"] = df[rider_col].astype("string").fillna("RDR-UNKNOWN")

    city_prefix = df["rider_id"].str.extract(r"^([A-Za-z]+)", expand=False).str.upper()
    df["city"] = city_prefix.map(CITY_CODE_MAP).fillna("Bengaluru").astype("string")

    city_type_src = "City" if "City" in df.columns else "city_type"
    city_type_raw = df[city_type_src].astype("string").fillna("Urban")
    df["city_type"] = (
        city_type_raw.replace({"Metropolitian": "Metropolitan", "Semi-Urban": "Semi-Urban"})
        .fillna("Urban")
        .astype("string")
    )

    weather_src = "Weatherconditions" if "Weatherconditions" in df.columns else "weather"
    weather_clean = (
        df[weather_src]
        .astype("string")
        .str.replace(r"^conditions\s+", "", regex=True)
        .str.strip()
        .replace({"NaN": pd.NA, "nan": pd.NA})
    )
    df["weather"] = weather_clean.fillna("unknown").astype("string")

    traffic_src = (
        "Road_traffic_density" if "Road_traffic_density" in df.columns else "traffic_density"
    )
    df["traffic_density"] = df[traffic_src].astype("string").fillna("Medium")

    veh_src = "Type_of_vehicle" if "Type_of_vehicle" in df.columns else "vehicle_type"
    df["vehicle_type"] = df[veh_src].astype("string").str.lower().fillna("motorcycle")

    order_type_src = "Type_of_order" if "Type_of_order" in df.columns else "order_type"
    if order_type_src in df.columns:
        df["order_type"] = df[order_type_src].astype("string").fillna("Meal")
    else:
        df["order_type"] = pd.Series("Meal", index=df.index, dtype="string")

    # 5. Numeric & boolean fields
    age_src = "Delivery_person_Age" if "Delivery_person_Age" in df.columns else "rider_age"
    age_values = (
        df[age_src] if age_src in df.columns else pd.Series(np.nan, index=df.index, dtype="float64")
    )
    df["rider_age"] = pd.to_numeric(age_values, errors="coerce").astype("float32")

    rating_src = (
        "Delivery_person_Ratings" if "Delivery_person_Ratings" in df.columns else "rider_rating"
    )
    rating_values = (
        df[rating_src]
        if rating_src in df.columns
        else pd.Series(np.nan, index=df.index, dtype="float64")
    )
    df["rider_rating"] = (
        pd.to_numeric(rating_values, errors="coerce").clip(1.0, 5.0).astype("float32")
    )

    vehicle_values = (
        df["Vehicle_condition"]
        if "Vehicle_condition" in df.columns
        else pd.Series(1, index=df.index, dtype="float64")
    )
    df["vehicle_condition"] = (
        pd.to_numeric(vehicle_values, errors="coerce").fillna(1).astype("int8")
    )
    multiple_values = (
        df["multiple_deliveries"]
        if "multiple_deliveries" in df.columns
        else pd.Series(0, index=df.index, dtype="float64")
    )
    df["multiple_deliveries"] = (
        pd.to_numeric(multiple_values, errors="coerce").fillna(0).clip(0, 3).astype("int8")
    )

    fest_src = "Festival" if "Festival" in df.columns else "is_festival"
    fest_raw = df[fest_src].astype("string").str.lower().fillna("no")
    df["is_festival"] = fest_raw.isin(["yes", "true", "1"]).astype("bool")

    time_src = "Time_taken(min)" if "Time_taken(min)" in df.columns else "actual_delivery_min"
    actual_min = (
        df[time_src]
        .astype("string")
        .str.replace(r"^\(min\)\s*", "", regex=True)
        .pipe(pd.to_numeric, errors="coerce")
    )
    df = df.loc[actual_min.notna()].copy()
    df["actual_delivery_min"] = actual_min.loc[df.index].round().astype("int16")

    # 6. Chronological order + deterministic ZMT-{CITY}-{YYYYMMDD}-{6 digits} IDs
    df = df.sort_values(["order_placed_at", "rider_id"], kind="mergesort").reset_index(drop=True)
    city_codes = df["city"].map(CITY_SHORT_CODE).fillna("IND")
    date_part = df["order_placed_at"].dt.strftime("%Y%m%d")
    seq_part = (np.arange(len(df), dtype=np.int64) % 900_000 + 100_000).astype(str)
    df["order_id"] = ("ZMT-" + city_codes + "-" + date_part + "-" + pd.Series(seq_part)).astype(
        "string"
    )

    keep_cols = [
        "order_id",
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
        "order_type",
        "rider_age",
        "rider_rating",
        "vehicle_condition",
        "multiple_deliveries",
        "is_festival",
        "actual_delivery_min",
    ]
    cleaned = df[keep_cols].copy()
    logger.info("Cleaned orders_base: %d valid rows retained", len(cleaned))
    return cleaned


def load_orders_base(path: str | Path) -> pd.DataFrame:
    """Load and clean the raw Kaggle Food Delivery CSV (``orders_base.csv``).

    Args:
        path: Path to ``data/raw/orders_base.csv``.

    Returns:
        Cleaned, typed DataFrame.

    Raises:
        FileNotFoundError: If the raw CSV file does not exist.
    """
    csv_path = Path(path)
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Raw dataset not found at {csv_path}. Download from "
            "https://www.kaggle.com/datasets/gauravmalik26/food-delivery-dataset "
            "and save as data/raw/orders_base.csv."
        )
    raw = pd.read_csv(csv_path, dtype=str, keep_default_na=True)
    logger.info("Read %d raw rows from %s", len(raw), csv_path)
    return clean_orders_base(raw)


def iter_ping_chunks(
    path: str | Path,
    chunk_size: int = 50_000,
) -> Iterator[pd.DataFrame]:
    """Stream large ``rider_pings`` CSV or Parquet tables in memory-bounded chunks (Section 6.2).

    Args:
        path: Path to a rider pings CSV or Parquet file.
        chunk_size: Maximum rows yielded per chunk.

    Yields:
        Typed DataFrame chunks containing rider ping rows.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        ValueError: If ``chunk_size`` is not positive.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer.")
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Rider pings file not found: {file_path}")

    if file_path.suffix.lower() == ".csv":
        reader = pd.read_csv(
            file_path,
            chunksize=chunk_size,
            dtype={
                "order_id": "string",
                "rider_id": "category",
                "lat": "float32",
                "lon": "float32",
                "speed_kmph": "float32",
            },
            parse_dates=["ping_ts"],
        )
        yield from reader
        return

    # Parquet chunked streaming via pyarrow if available, else slice fallback
    try:
        import pyarrow.parquet as pq  # type: ignore[import-untyped]

        parquet_file = pq.ParquetFile(file_path)
        for batch in parquet_file.iter_batches(batch_size=chunk_size):
            yield batch.to_pandas()
    except ImportError:
        full_df = pd.read_parquet(file_path)
        for start in range(0, len(full_df), chunk_size):
            yield full_df.iloc[start : start + chunk_size].copy()
