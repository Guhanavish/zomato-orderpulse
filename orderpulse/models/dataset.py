"""PyTorch OrderDataset, dense feature preprocessing, and cached MiniLM embeddings (Section 5.8)."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from numpy.typing import NDArray
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset

from orderpulse.core.logging import get_logger
from orderpulse.features.geo import l2_normalize

logger = get_logger(__name__)

EMBEDDING_BASE_COLS: tuple[str, ...] = (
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

CAT_INDEX_COLS: tuple[str, ...] = tuple(f"{c}_idx" for c in EMBEDDING_BASE_COLS)

DENSE_FEATURE_NAMES: tuple[str, ...] = (
    "distance_km",
    "promised_eta_min",
    "order_value_inr",
    "log_order_value",
    "rider_age",
    "rider_rating",
    "vehicle_condition",
    "multiple_deliveries",
    "is_festival",
    "avg_prep_time_min",
    "kitchen_capacity",
    "restaurant_rating",
    "is_cloud_kitchen",
    "order_hour",
    "day_of_week",
    "is_weekend",
    "is_match_window",
    "is_monsoon_month",
    "hour_sin",
    "hour_cos",
    "kitchen_load_30m",
    "zone_order_density_60m",
    "rider_rolling_speed_kmph",
    "rider_ping_age_sec",
    "refund_count_30d",
    "load_utilization",
    "weather_severity",
    "traffic_severity",
    "dist_x_traffic",
    "dist_x_weather",
    "festival_x_load",
    "eta_per_km",
)

WEATHER_SEVERITY_MAP: dict[str, float] = {
    "Sunny": 0.0,
    "Cloudy": 0.5,
    "Windy": 1.0,
    "Fog": 1.8,
    "Sandstorms": 2.0,
    "Stormy": 2.5,
    "unknown": 0.5,
}

TRAFFIC_SEVERITY_MAP: dict[str, float] = {
    "Low": 0.0,
    "Medium": 1.0,
    "High": 2.0,
    "Jam": 3.0,
    "unknown": 1.0,
}

TOKEN_RE = re.compile(r"[a-z0-9]+")


def build_dense_feature_matrix(df: pd.DataFrame) -> NDArray[np.float32]:
    """Build the 32 point-in-time dense features strictly from pre-delivery columns.

    Args:
        df: Processed feature DataFrame from Week 1 ``FeaturePipeline``.

    Returns:
        Float32 NumPy matrix of shape ``(len(df), 32)``.
    """
    n = len(df)

    def _col(name: str, default: float = 0.0) -> NDArray[np.float64]:
        if name not in df.columns:
            return np.full(n, default, dtype=np.float64)
        vals = pd.to_numeric(df[name], errors="coerce").fillna(default).to_numpy(dtype=np.float64)
        return vals

    distance = _col("distance_km", 3.0)
    promised_eta = _col("promised_eta_min", 30.0)
    order_value = _col("order_value_inr", 380.0)
    log_order_value = np.log1p(np.maximum(order_value, 0.0))
    rider_age = _col("rider_age", 29.0)
    rider_rating = _col("rider_rating", 4.6)
    vehicle_cond = _col("vehicle_condition", 1.0)
    mult_del = _col("multiple_deliveries", 0.0)
    is_fest = (
        df["is_festival"].astype(np.float64).to_numpy()
        if "is_festival" in df.columns
        else np.zeros(n, dtype=np.float64)
    )
    avg_prep = _col("avg_prep_time_min", 18.0)
    kitchen_cap = np.maximum(_col("kitchen_capacity", 10.0), 1.0)
    rest_rating = _col("restaurant_rating", 4.2)
    is_cloud = (
        df["is_cloud_kitchen"].astype(np.float64).to_numpy()
        if "is_cloud_kitchen" in df.columns
        else np.zeros(n)
    )
    order_hour = _col("order_hour", 19.0)
    day_of_week = _col("day_of_week", 3.0)
    is_weekend = _col("is_weekend", 0.0)
    is_match = _col("is_match_window", 0.0)
    is_monsoon = _col("is_monsoon_month", 0.0)
    hour_sin = _col("hour_sin", 0.0)
    hour_cos = _col("hour_cos", 1.0)
    kitchen_load = _col("kitchen_load_30m", 0.0)
    zone_density = _col("zone_order_density_60m", 0.0)
    rider_speed = _col("rider_rolling_speed_kmph", 22.0)
    ping_age = _col("rider_ping_age_sec", 60.0)
    refund_cnt = _col("refund_count_30d", 0.0)

    weather_s = (
        df["weather"].astype("string").fillna("unknown")
        if "weather" in df.columns
        else pd.Series("unknown", index=df.index, dtype="string")
    )
    traffic_s = (
        df["traffic_density"].astype("string").fillna("unknown")
        if "traffic_density" in df.columns
        else pd.Series("unknown", index=df.index, dtype="string")
    )
    weather_sev = weather_s.map(WEATHER_SEVERITY_MAP).fillna(0.5).to_numpy(dtype=np.float64)
    traffic_sev = traffic_s.map(TRAFFIC_SEVERITY_MAP).fillna(1.0).to_numpy(dtype=np.float64)

    load_util = kitchen_load / kitchen_cap
    dist_x_traffic = distance * traffic_sev
    dist_x_weather = distance * weather_sev
    fest_x_load = is_fest * (1.0 + kitchen_load)
    eta_per_km = promised_eta / np.maximum(distance, 0.25)

    cols = [
        distance,
        promised_eta,
        order_value,
        log_order_value,
        rider_age,
        rider_rating,
        vehicle_cond,
        mult_del,
        is_fest,
        avg_prep,
        kitchen_cap,
        rest_rating,
        is_cloud,
        order_hour,
        day_of_week,
        is_weekend,
        is_match,
        is_monsoon,
        hour_sin,
        hour_cos,
        kitchen_load,
        zone_density,
        rider_speed,
        ping_age,
        refund_cnt,
        load_util,
        weather_sev,
        traffic_sev,
        dist_x_traffic,
        dist_x_weather,
        fest_x_load,
        eta_per_km,
    ]
    mat = np.column_stack(cols).astype(np.float32)
    cleaned: NDArray[np.float32] = np.nan_to_num(mat, nan=0.0, posinf=0.0, neginf=0.0)
    return cleaned


class DensePreprocessor:
    """Fits StandardScaler on training dense features and builds standardized inputs."""

    def __init__(self) -> None:
        self.scaler: StandardScaler = StandardScaler()
        self.feature_names: tuple[str, ...] = DENSE_FEATURE_NAMES
        self.is_fitted_: bool = False

    def fit(self, df: pd.DataFrame) -> DensePreprocessor:
        """Fit scaler parameters strictly on training rows.

        Args:
            df: Training split DataFrame.

        Returns:
            Fitted ``DensePreprocessor`` instance.
        """
        raw = build_dense_feature_matrix(df)
        self.scaler.fit(raw)
        self.is_fitted_ = True
        return self

    def transform(self, df: pd.DataFrame) -> NDArray[np.float32]:
        """Transform DataFrame into standardized float32 dense matrix.

        Args:
            df: Feature DataFrame.

        Returns:
            Standardized float32 matrix of shape ``(len(df), 32)``.

        Raises:
            RuntimeError: If called before ``fit()``.
        """
        if not self.is_fitted_:
            raise RuntimeError("DensePreprocessor must be fitted before transform().")
        raw = build_dense_feature_matrix(df)
        scaled: NDArray[np.float32] = np.asarray(self.scaler.transform(raw), dtype=np.float32)
        clipped: NDArray[np.float32] = np.clip(scaled, -10.0, 10.0)
        return clipped


def extract_cat_indices(df: pd.DataFrame) -> NDArray[np.int64]:
    """Extract the 10 integer categorical embedding index columns as ``int64``.

    Args:
        df: Feature DataFrame containing ``*_idx`` columns produced by ``FeaturePipeline``.

    Returns:
        Int64 array of shape ``(len(df), len(CAT_INDEX_COLS))``.
    """
    n = len(df)
    arrays: list[NDArray[np.int64]] = []
    for col in CAT_INDEX_COLS:
        if col in df.columns:
            arr = pd.to_numeric(df[col], errors="coerce").fillna(0).to_numpy(dtype=np.int64)
            arr = np.maximum(arr, 0)
        else:
            arr = np.zeros(n, dtype=np.int64)
        arrays.append(arr)
    return np.column_stack(arrays)


def infer_vocab_sizes(df: pd.DataFrame) -> dict[str, int]:
    """Infer embedding vocabulary sizes (max index + 1, minimum 2) from feature columns.

    Args:
        df: Feature DataFrame (typically full or training frame).

    Returns:
        Mapping from base categorical column name to vocabulary size (including ``<UNK>`` 0).
    """
    sizes: dict[str, int] = {}
    for base_col, idx_col in zip(EMBEDDING_BASE_COLS, CAT_INDEX_COLS, strict=True):
        if idx_col in df.columns:
            max_idx = int(pd.to_numeric(df[idx_col], errors="coerce").fillna(0).max())
            sizes[base_col] = max(2, max_idx + 1)
        else:
            sizes[base_col] = 2
    return sizes


def _hashed_text_embeddings(notes: list[str], dim: int = 384) -> NDArray[np.float32]:
    """Deterministic L2-normalised 384-d hashed token/bigram fallback embedding."""
    unique_notes = sorted(set(notes))
    lookup: dict[str, NDArray[np.float32]] = {}
    for text in unique_notes:
        vec = np.zeros(dim, dtype=np.float32)
        tokens = TOKEN_RE.findall(text.lower())
        bigrams = [f"{tokens[i]}_{tokens[i + 1]}" for i in range(len(tokens) - 1)]
        features = tokens + bigrams
        for feat in features:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            val = int.from_bytes(digest, "little")
            bucket = val % dim
            sign = 1.0 if ((val >> 16) & 1) == 0 else -1.0
            vec[bucket] += sign
        lookup[text] = l2_normalize(vec)
    out = np.vstack([lookup[text] for text in notes]).astype(np.float32)
    return out


def compute_kitchen_note_embeddings(
    notes: pd.Series,
    cache_path: Path | None = None,
    model_name: str = "paraphrase-multilingual-MiniLM-L12-v2",
    dim: int = 384,
    use_sentence_transformers: bool = True,
) -> NDArray[np.float32]:
    """Pre-compute and cache L2-normalised 384-d kitchen-note embeddings (Section 5.8).

    Encodes only unique kitchen notes (fast even on 45k orders), caches to Parquet when
    ``cache_path`` is provided, and maps back to all rows without re-embedding inside the
    training loop. Falls back cleanly to deterministic hashed embeddings if
    ``sentence-transformers`` is unavailable or disabled.

    Args:
        notes: Series of ``kitchen_note`` strings aligned with orders.
        cache_path: Optional cache file path (e.g. ``data/processed/kitchen_embeddings.parquet``).
        model_name: HuggingFace SentenceTransformers model name.
        dim: Embedding dimension (default 384 for MiniLM).
        use_sentence_transformers: Whether to attempt loading ``SentenceTransformer``.

    Returns:
        L2-normalised float32 array of shape ``(len(notes), dim)``.
    """
    note_list = notes.astype("string").fillna("").tolist()
    n_rows = len(note_list)
    if n_rows == 0:
        return np.zeros((0, dim), dtype=np.float32)

    # Check cache first (keyed by unique note text so any split/slice can reuse it)
    cached_map: dict[str, NDArray[np.float32]] = {}
    if cache_path is not None and cache_path.exists():
        try:
            cache_df = pd.read_parquet(cache_path)
            if "kitchen_note" in cache_df.columns and "embedding" in cache_df.columns:
                cached_map = {
                    str(k): np.asarray(v, dtype=np.float32)
                    for k, v in zip(cache_df["kitchen_note"], cache_df["embedding"], strict=True)
                }
        except Exception as exc:
            logger.warning("Could not read embedding cache at %s: %s", cache_path, exc)

    unique_notes = sorted(set(note_list))
    missing_notes = [t for t in unique_notes if t not in cached_map]

    if missing_notes:
        new_vecs: NDArray[np.float32] | None = None
        if use_sentence_transformers:
            try:
                from sentence_transformers import SentenceTransformer

                encoder = SentenceTransformer(model_name)
                encoded = encoder.encode(
                    missing_notes,
                    batch_size=64,
                    show_progress_bar=False,
                    convert_to_numpy=True,
                    normalize_embeddings=True,
                )
                new_vecs = l2_normalize(np.asarray(encoded, dtype=np.float32))
                logger.info(
                    "Encoded %d unique kitchen notes with %s", len(missing_notes), model_name
                )
            except Exception as exc:
                logger.warning(
                    "SentenceTransformer unavailable (%s); using hashed 384-d fallback",
                    exc,
                )

        if new_vecs is None:
            new_vecs = _hashed_text_embeddings(missing_notes, dim=dim)

        for text, vec in zip(missing_notes, new_vecs, strict=True):
            cached_map[text] = vec

        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            try:
                save_df = pd.DataFrame(
                    {
                        "kitchen_note": list(cached_map.keys()),
                        "embedding": [v.tolist() for v in cached_map.values()],
                    }
                )
                save_df.to_parquet(cache_path, index=False)
                logger.info(
                    "Cached %d unique kitchen-note embeddings to %s",
                    len(save_df),
                    cache_path,
                )
            except ImportError:
                logger.warning(
                    "Parquet engine unavailable; skipping Parquet embedding cache write."
                )

    stacked: NDArray[np.float32] = np.vstack([cached_map[t] for t in note_list]).astype(np.float32)
    return stacked


class OrderDataset(Dataset[dict[str, torch.Tensor]]):
    """PyTorch Dataset returning categorical, dense, and text tensors plus both labels (Day 7)."""

    def __init__(
        self,
        cat_ids: NDArray[np.int64],
        dense: NDArray[np.float32],
        text_emb: NDArray[np.float32],
        delay_min: NDArray[np.float32],
        sla_breach: NDArray[np.float32],
    ) -> None:
        """Initialize tensor views for fast indexed batch loading.

        Args:
            cat_ids: Integer categorical IDs ``[N, n_cats]``.
            dense: Standardized dense features ``[N, dense_dim]``.
            text_emb: L2-normalised kitchen note embeddings ``[N, 384]``.
            delay_min: Continuous regression target ``[N]``.
            sla_breach: Binary classification target ``[N]`` in ``{0.0, 1.0}``.
        """
        n = len(delay_min)
        if not (len(cat_ids) == len(dense) == len(text_emb) == len(sla_breach) == n):
            raise ValueError("All inputs to OrderDataset must share the same row count.")
        self.cat_ids = torch.as_tensor(cat_ids, dtype=torch.long)
        self.dense = torch.as_tensor(dense, dtype=torch.float32)
        self.text_emb = torch.as_tensor(text_emb, dtype=torch.float32)
        self.delay_min = torch.as_tensor(delay_min, dtype=torch.float32)
        self.sla_breach = torch.as_tensor(sla_breach, dtype=torch.float32)

    def __len__(self) -> int:
        """Return total number of order examples."""
        return int(self.delay_min.shape[0])

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        """Return one example dictionary of tensors."""
        return {
            "cat_ids": self.cat_ids[idx],
            "dense": self.dense[idx],
            "text_emb": self.text_emb[idx],
            "delay_min": self.delay_min[idx],
            "sla_breach": self.sla_breach[idx],
        }


def order_collate_fn(batch: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    """Custom collate function stacking order sample dictionaries into a batch dict.

    Args:
        batch: Non-empty list of sample dictionaries from ``OrderDataset``.

    Returns:
        Batched dictionary of stacked tensors.
    """
    keys = batch[0].keys()
    return {k: torch.stack([sample[k] for sample in batch], dim=0) for k in keys}


def build_dataloaders(
    train_ds: OrderDataset,
    val_ds: OrderDataset,
    test_ds: OrderDataset,
    batch_size: int = 256,
    num_workers: int = 0,
    pin_memory: bool = False,
) -> dict[str, DataLoader[dict[str, torch.Tensor]]]:
    """Create train, validation, and test DataLoaders with custom ``order_collate_fn``.

    Args:
        train_ds: Training ``OrderDataset``.
        val_ds: Validation ``OrderDataset``.
        test_ds: Test ``OrderDataset``.
        batch_size: Mini-batch size.
        num_workers: DataLoader worker processes.
        pin_memory: Enable pinned host memory when training on CUDA.

    Returns:
        Dictionary with ``train``, ``val``, and ``test`` DataLoaders.
    """
    drop_last = len(train_ds) > batch_size
    common_kwargs: dict[str, Any] = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "pin_memory": pin_memory,
        "collate_fn": order_collate_fn,
    }
    return {
        "train": DataLoader(train_ds, shuffle=True, drop_last=drop_last, **common_kwargs),
        "val": DataLoader(val_ds, shuffle=False, drop_last=False, **common_kwargs),
        "test": DataLoader(test_ds, shuffle=False, drop_last=False, **common_kwargs),
    }
