"""Unit tests for custom decorators, API schemas, PSI drift monitor, and async load test."""

from __future__ import annotations

import asyncio
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from pydantic import ValidationError

from orderpulse.api.deps import build_container
from orderpulse.api.schemas import AgentResolveRequest, RiskScoreRequest
from orderpulse.core.decorators import (
    async_retry_with_backoff,
    log_execution_latency,
    ttl_cache,
)
from orderpulse.evaluation.drift import compute_psi, run_drift_report
from orderpulse.evaluation.final_report import build_final_report
from orderpulse.evaluation.load_test import run_load_test


class TestCoreDecoratorsSchemasDriftAndLoad(unittest.TestCase):
    """Verify Week 4 engineering decorators, Pydantic v2 contracts, drift PSI, and load test."""

    def test_async_retry_with_backoff_recovers_on_transient_error(self) -> None:
        attempts = {"n": 0}

        @async_retry_with_backoff(
            max_attempts=3, base_delay=0.005, jitter=False, retry_on=(TimeoutError,)
        )
        async def flaky() -> str:
            attempts["n"] += 1
            if attempts["n"] < 2:
                raise TimeoutError("transient")
            return "recovered"

        self.assertEqual(asyncio.run(flaky()), "recovered")
        self.assertEqual(attempts["n"], 2)

    def test_ttl_cache_and_latency_decorator_preserve_results(self) -> None:
        calls = {"n": 0}

        @log_execution_latency
        @ttl_cache(ttl_seconds=60.0)
        def compute(x: int) -> int:
            calls["n"] += 1
            return x * 2

        self.assertEqual(compute(5), 10)
        self.assertEqual(compute(5), 10)
        self.assertEqual(calls["n"], 1)

    def test_api_schemas_enforce_strict_id_formats_and_forbid_extras(self) -> None:
        req = RiskScoreRequest(
            order_id="ZMT-BLR-20240712-884213",
            restaurant_id="RST-BLR-04417",
            zone_id="BLR-KORAMANGALA-05",
            order_placed_at="2024-07-12T20:41:00+05:30",
            distance_km=4.8,
        )
        self.assertEqual(req.order_id, "ZMT-BLR-20240712-884213")

        with self.assertRaises(ValidationError):
            AgentResolveRequest(
                order_id="BAD-ID",
                customer_id="CUS-77120934",
                message="late",
            )

    def test_psi_drift_detects_shifted_distribution_and_stays_low_when_stable(self) -> None:
        rng = np.random.default_rng(42)
        ref = rng.normal(10.0, 2.0, size=1000)
        same = rng.normal(10.0, 2.0, size=1000)
        shifted = rng.normal(16.0, 2.0, size=1000)

        self.assertLess(compute_psi(ref, same), 0.10)
        self.assertGreater(compute_psi(ref, shifted), 0.20)

        df = pd.DataFrame(
            {
                "split": ["train"] * 500 + ["test"] * 500,
                "is_festival": [False] * 800 + [True] * 200,
                "distance_km": np.concatenate([ref[:500], same[:500]]),
                "kitchen_load_30m": np.concatenate([ref[:500], shifted[:500]]),
                "zone_order_density_60m": np.concatenate([ref[:500], same[:500]]),
                "order_value_inr": np.concatenate([ref[:500], same[:500]]),
                "delay_min": np.concatenate([ref[:500], same[:500]]),
            }
        )
        with tempfile.TemporaryDirectory() as td:
            rep = run_drift_report(df, out_path=Path(td) / "drift.json")
            self.assertTrue(rep["any_test_alert"])

    def test_concurrent_load_test_and_final_report_compile(self) -> None:
        container = build_container(use_st=False)
        with tempfile.TemporaryDirectory() as td:
            rep_dir = Path(td)
            summary = asyncio.run(
                run_load_test(
                    concurrency=10,
                    requests_per_endpoint=20,
                    reports_dir=rep_dir,
                    container=container,
                )
            )
            self.assertLess(summary["risk_score"]["p95_ms"], 40.0)
            self.assertLess(summary["agent_resolve"]["p95_ms"], 3500.0)
            final_p = build_final_report(reports_dir=rep_dir)
            self.assertTrue(final_p.exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
