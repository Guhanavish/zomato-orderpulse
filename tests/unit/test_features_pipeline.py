"""Unit tests for leak-free rolling windows, time split, memory reduction, and code rules."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from orderpulse.data.enrich import build_supporting_tables
from orderpulse.data.loaders import clean_orders_base
from orderpulse.features.pipeline import (
    FeaturePipeline,
    generate_synthetic_orders_base,
    run_feature_pipeline,
    time_based_split,
)
from orderpulse.features.rolling import (
    add_rolling_load_features,
    attach_customer_refund_history,
)


class TestFeaturesAndGateCriteria(unittest.TestCase):
    """Enforce all Week 1 Mentor Gate-Check criteria automatically."""

    def test_rolling_closed_left_prevents_future_order_leakage(self) -> None:
        """Adding future orders after t_i must NEVER change kitchen_load_30m or zone
        density at t_i."""
        base_orders = pd.DataFrame(
            {
                "order_id": [
                    "ZMT-BLR-20240701-100001",
                    "ZMT-BLR-20240701-100002",
                    "ZMT-BLR-20240701-100003",
                ],
                "restaurant_id": ["RST-BLR-00001", "RST-BLR-00001", "RST-BLR-00001"],
                "zone_id": ["BLR-ZONE-01", "BLR-ZONE-01", "BLR-ZONE-01"],
                "order_placed_at": pd.to_datetime(
                    [
                        "2024-07-01 20:00:00+05:30",
                        "2024-07-01 20:10:00+05:30",
                        "2024-07-01 20:20:00+05:30",
                    ]
                ),
            }
        )
        res_base = add_rolling_load_features(base_orders)
        # First order sees 0 prior orders, second sees 1, third sees 2 (strictly closed='left')
        self.assertEqual(res_base["kitchen_load_30m"].tolist(), [0.0, 1.0, 2.0])

        # Inject a surge of future orders at 20:21 (after order 3)
        future_burst = pd.DataFrame(
            {
                "order_id": [f"ZMT-BLR-20240701-10001{i}" for i in range(5)],
                "restaurant_id": ["RST-BLR-00001"] * 5,
                "zone_id": ["BLR-ZONE-01"] * 5,
                "order_placed_at": pd.to_datetime(["2024-07-01 20:21:00+05:30"] * 5),
            }
        )
        res_aug = add_rolling_load_features(
            pd.concat([base_orders, future_burst], ignore_index=True)
        )
        # Past 3 orders must remain completely unchanged
        self.assertEqual(res_aug.iloc[:3]["kitchen_load_30m"].tolist(), [0.0, 1.0, 2.0])
        self.assertEqual(res_aug.iloc[:3]["zone_order_density_60m"].tolist(), [0.0, 1.0, 2.0])

    def test_refund_count_30d_excludes_future_tickets(self) -> None:
        orders = pd.DataFrame(
            {
                "order_id": ["ZMT-BLR-20240701-100001", "ZMT-BLR-20240710-100002"],
                "customer_id": ["CUS-10000001", "CUS-10000001"],
                "order_placed_at": pd.to_datetime(
                    ["2024-07-01 12:00:00+05:30", "2024-07-10 12:00:00+05:30"]
                ),
            }
        )
        tickets = pd.DataFrame(
            {
                "customer_id": ["CUS-10000001", "CUS-10000001"],
                "created_at": pd.to_datetime(
                    ["2024-07-01 13:00:00+05:30", "2024-07-15 13:00:00+05:30"]
                ),
                "resolution": ["credit", "refund"],
            }
        )
        out = attach_customer_refund_history(orders, tickets)
        # Order 1 (12:00) happened BEFORE ticket 1 (13:00) -> 0; Order 2 (Jul 10)
        # sees only ticket 1 -> 1
        self.assertEqual(out["refund_count_30d"].tolist(), [0, 1])

    def test_time_based_split_has_zero_date_overlap(self) -> None:
        raw = generate_synthetic_orders_base(n_rows=300, seed=42)
        cleaned = clean_orders_base(raw)
        split_df = time_based_split(cleaned, ts_col="order_placed_at")
        dates = pd.to_datetime(split_df["order_placed_at"]).dt.date
        train_max = dates.loc[split_df["split"] == "train"].max()
        val_min = dates.loc[split_df["split"] == "val"].min()
        val_max = dates.loc[split_df["split"] == "val"].max()
        test_min = dates.loc[split_df["split"] == "test"].min()
        self.assertLess(train_max, val_min)
        self.assertLess(val_max, test_min)

    def test_feature_pipeline_unseen_id_maps_to_zero_and_end_to_end_memory_saving(self) -> None:
        raw = generate_synthetic_orders_base(n_rows=600, seed=42)
        with tempfile.TemporaryDirectory() as tmp_dir:
            summary = run_feature_pipeline(processed_dir=tmp_dir, seed=42, raw_df_override=raw)
            self.assertGreaterEqual(summary["memory_reduction_pct"], 60.0)
            self.assertLess(summary["elapsed_seconds"], 90.0)
            self.assertTrue((Path(tmp_dir) / "feature_vocab.json").exists())

        # Verify unseen restaurant_id maps to index 0 (Section 5.8 cold-start safety)
        enriched = build_supporting_tables(
            clean_orders_base(raw.iloc[:100]), seed=42, pings_per_order=3
        )
        raw_feats = FeaturePipeline.build_raw_features(enriched)
        pipe = FeaturePipeline().fit(raw_feats.iloc[:80])
        unseen_slice = raw_feats.iloc[80:].copy()
        unseen_slice["restaurant_id"] = "RST-NEW-99999"
        transformed = pipe.transform(unseen_slice)
        self.assertTrue((transformed["restaurant_id_idx"] == 0).all())
        self.assertTrue(np.isfinite(transformed["rider_age"]).all())

    def test_zero_row_wise_pandas_loops_in_orderpulse_package(self) -> None:
        """Gate-Check #1: grep verifies zero iterrows/itertuples/apply(axis=1) in orderpulse/."""
        import re

        pkg_root = Path(__file__).resolve().parent.parent.parent / "orderpulse"
        for py_file in pkg_root.rglob("*.py"):
            src = py_file.read_text(encoding="utf-8")
            for pattern in (".iterrows(", ".itertuples("):
                self.assertNotIn(
                    pattern,
                    src,
                    f"Forbidden row-wise loop pattern '{pattern}' found in {py_file}",
                )
            self.assertIsNone(
                re.search(r"\.apply\([^)]*axis\s*=\s*1", src),
                f"Forbidden row-wise .apply(axis=1) found in {py_file}",
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
