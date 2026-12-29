"""Unit tests for raw cleaning quirks, Pydantic validation, enrichment, and chunk streaming."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from orderpulse.data.enrich import build_supporting_tables
from orderpulse.data.loaders import clean_orders_base, iter_ping_chunks, load_orders_base
from orderpulse.data.validation import DataValidationError, validate_orders_frame
from orderpulse.features.pipeline import generate_synthetic_orders_base


class TestDataLoadersValidationAndEnrich(unittest.TestCase):
    """Verify cleaning edge cases, seeded enrichment, validation, and iter_ping_chunks()."""

    def test_cleaning_handles_midnight_rollover_coords_typos_and_string_nulls(self) -> None:
        raw = pd.DataFrame(
            [
                {
                    "ID": "0x1",
                    "Delivery_person_ID": "BANRES01DEL01",
                    "Delivery_person_Age": "NaN ",
                    "Delivery_person_Ratings": "4.8",
                    "Restaurant_latitude": -12.9716,  # negative -> repair via abs()
                    "Restaurant_longitude": 77.5946,
                    "Delivery_location_latitude": 12.9352,
                    "Delivery_location_longitude": 77.6245,
                    "Order_Date": "12-07-2024",
                    "Time_Orderd": "23:52:00",
                    "Time_Order_picked": "00:05:00",  # midnight rollover!
                    "Weatherconditions": "conditions Stormy",
                    "Road_traffic_density": "Jam ",
                    "Vehicle_condition": "2",
                    "Type_of_order": "Meal ",
                    "Type_of_vehicle": "motorcycle ",
                    "multiple_deliveries": "1",
                    "Festival": "Yes ",
                    "City": "Metropolitian ",
                    "Time_taken(min)": "(min) 38",
                },
                {
                    "ID": "0x2",
                    "Delivery_person_ID": "MUMRES02DEL01",
                    "Delivery_person_Age": "27",
                    "Delivery_person_Ratings": "4.5",
                    "Restaurant_latitude": 0.0,  # irreparable zero coord -> must drop
                    "Restaurant_longitude": 0.0,
                    "Delivery_location_latitude": 19.07,
                    "Delivery_location_longitude": 72.88,
                    "Order_Date": "12-07-2024",
                    "Time_Orderd": "19:10:00",
                    "Time_Order_picked": "19:22:00",
                    "Weatherconditions": "conditions Sunny",
                    "Road_traffic_density": "Low ",
                    "Vehicle_condition": "1",
                    "Type_of_order": "Snack ",
                    "Type_of_vehicle": "scooter ",
                    "multiple_deliveries": "0",
                    "Festival": "No ",
                    "City": "Urban ",
                    "Time_taken(min)": "(min) 20",
                },
            ]
        )
        cleaned = clean_orders_base(raw)
        self.assertEqual(len(cleaned), 1)
        row = cleaned.iloc[0]
        self.assertEqual(row["city"], "Bengaluru")
        self.assertEqual(row["city_type"], "Metropolitan")
        self.assertEqual(row["weather"], "Stormy")
        self.assertTrue(pd.isna(row["rider_age"]))
        self.assertEqual(int(row["actual_delivery_min"]), 38)
        self.assertGreater(row["picked_up_at"], row["order_placed_at"])
        self.assertAlmostEqual(
            (row["picked_up_at"] - row["order_placed_at"]).total_seconds() / 60.0, 13.0, places=3
        )

    def test_enrichment_is_seeded_reproducible_and_passes_validation(self) -> None:
        raw = generate_synthetic_orders_base(n_rows=120, seed=42)
        cleaned = clean_orders_base(raw)
        e1 = build_supporting_tables(cleaned, seed=42, pings_per_order=4)
        e2 = build_supporting_tables(cleaned, seed=42, pings_per_order=4)

        pd.testing.assert_frame_equal(e1.orders, e2.orders)
        pd.testing.assert_frame_equal(e1.support_tickets, e2.support_tickets)

        summary = validate_orders_frame(e1.orders, raise_on_error=True)
        self.assertTrue(summary.passed)

    def test_validation_fails_loudly_on_invalid_order_value(self) -> None:
        raw = generate_synthetic_orders_base(n_rows=30, seed=42)
        enriched = build_supporting_tables(clean_orders_base(raw), seed=42, pings_per_order=3)
        bad = enriched.orders.copy()
        bad.loc[0, "order_value_inr"] = -10.0
        with self.assertRaises(DataValidationError):
            validate_orders_frame(bad, raise_on_error=True)

    def test_iter_ping_chunks_streams_csv_in_bounded_chunks(self) -> None:
        raw = generate_synthetic_orders_base(n_rows=40, seed=42)
        enriched = build_supporting_tables(clean_orders_base(raw), seed=42, pings_per_order=5)
        with tempfile.TemporaryDirectory() as tmp_dir:
            csv_path = Path(tmp_dir) / "rider_pings.csv"
            enriched.rider_pings.to_csv(csv_path, index=False)
            chunks = list(iter_ping_chunks(csv_path, chunk_size=30))
            self.assertGreater(len(chunks), 1)
            self.assertEqual(sum(len(c) for c in chunks), len(enriched.rider_pings))

    def test_load_orders_base_missing_raises(self) -> None:
        with self.assertRaises(FileNotFoundError):
            load_orders_base(Path(tempfile.gettempdir()) / "missing_orders_base_xyz.csv")


if __name__ == "__main__":
    unittest.main(verbosity=2)
