"""Shared pytest fixtures for OrderPulse unit tests."""

from __future__ import annotations

import pandas as pd
import pytest

from orderpulse.data.enrich import EnrichedDataset, build_supporting_tables
from orderpulse.data.loaders import clean_orders_base
from orderpulse.features.pipeline import generate_synthetic_orders_base


@pytest.fixture(scope="session")
def sample_raw_orders() -> pd.DataFrame:
    """Return a deterministic synthetic Kaggle-schema raw orders frame."""
    return generate_synthetic_orders_base(n_rows=400, seed=42)


@pytest.fixture(scope="session")
def sample_enriched(sample_raw_orders: pd.DataFrame) -> EnrichedDataset:
    """Return cleaned and enriched five-table dataset for fast unit tests."""
    cleaned = clean_orders_base(sample_raw_orders)
    return build_supporting_tables(cleaned, seed=42, pings_per_order=4)
