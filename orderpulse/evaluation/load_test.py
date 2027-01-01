"""Async 50-concurrent-user load test harness writing reports/load_test.md (Day 18)."""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from orderpulse.api.deps import AppContainer, build_container
from orderpulse.config import ROOT_DIR
from orderpulse.core.logging import get_logger
from orderpulse.core.protocols import OrderFeatures

logger = get_logger(__name__)


async def run_load_test(
    concurrency: int = 50,
    requests_per_endpoint: int = 100,
    reports_dir: Path | None = None,
    container: AppContainer | None = None,
) -> dict[str, Any]:
    """Benchmark ``/v1/risk/score`` and ``/v1/agent/resolve`` under concurrent async load."""
    cont = container or build_container(use_st=False)
    rep_dir = reports_dir or (ROOT_DIR / "reports")
    rep_dir.mkdir(parents=True, exist_ok=True)
    sem = asyncio.Semaphore(concurrency)

    sample_features = OrderFeatures(
        order_id="ZMT-BLR-20240712-884213",
        restaurant_id="RST-BLR-04417",
        zone_id="BLR-KORAMANGALA-05",
        order_placed_at="2024-07-12T20:41:00+05:30",
        distance_km=4.8,
        weather="Stormy",
        traffic_density="Jam",
        is_festival=False,
        kitchen_note="Biryani batch delayed, 2 large party orders ahead",
    )

    async def _one_risk() -> float:
        async with sem:
            t0 = time.perf_counter()
            await cont.predictor.predict(sample_features)
            return (time.perf_counter() - t0) * 1000.0

    async def _one_agent(idx: int) -> float:
        async with sem:
            t0 = time.perf_counter()
            await cont.agent.resolve(
                order_id=f"ZMT-BLR-20240712-{880000 + idx:06d}",
                customer_id="CUS-77120934",
                message="bhai 50 min ho gaye, khana thanda aaya, refund chahiye",
            )
            return (time.perf_counter() - t0) * 1000.0

    t_risk_start = time.perf_counter()
    risk_lats = await asyncio.gather(*[_one_risk() for _ in range(requests_per_endpoint)])
    risk_wall = max(time.perf_counter() - t_risk_start, 1e-6)

    t_agent_start = time.perf_counter()
    agent_lats = await asyncio.gather(*[_one_agent(i) for i in range(requests_per_endpoint)])
    agent_wall = max(time.perf_counter() - t_agent_start, 1e-6)

    summary: dict[str, Any] = {
        "concurrency": concurrency,
        "requests_per_endpoint": requests_per_endpoint,
        "model_version": cont.predictor.model_version,
        "llm_mode": cont.llm_mode,
        "risk_score": {
            "p50_ms": round(float(np.percentile(risk_lats, 50)), 2),
            "p95_ms": round(float(np.percentile(risk_lats, 95)), 2),
            "p99_ms": round(float(np.percentile(risk_lats, 99)), 2),
            "rps": round(requests_per_endpoint / risk_wall, 1),
            "target_p95_ms": 40.0,
        },
        "agent_resolve": {
            "p50_ms": round(float(np.percentile(agent_lats, 50)), 2),
            "p95_ms": round(float(np.percentile(agent_lats, 95)), 2),
            "p99_ms": round(float(np.percentile(agent_lats, 99)), 2),
            "rps": round(requests_per_endpoint / agent_wall, 1),
            "target_p95_ms": 3500.0,
        },
    }

    r_s = summary["risk_score"]
    a_s = summary["agent_resolve"]
    md = "\n".join(
        [
            "# OrderPulse — Load Test & Concurrency Benchmark Report",
            "",
            f"- **Concurrency:** `{concurrency}` users (`asyncio.Semaphore({concurrency})`), "
            f"`{requests_per_endpoint}` requests per endpoint.",
            f"- **Model Backend:** `{summary['model_version']}` | "
            f"**LLM Mode:** `{summary['llm_mode']}`",
            "",
            "## Latency Percentiles vs. PRD Section 2.4 Targets",
            "| Endpoint | P50 (ms) | P95 (ms) | P99 (ms) | Throughput (req/s) | PRD P95 Target |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
            f"| `POST /v1/risk/score` | {r_s['p50_ms']} | {r_s['p95_ms']} | "
            f"{r_s['p99_ms']} | {r_s['rps']} | < 40 ms |",
            f"| `POST /v1/agent/resolve` | {a_s['p50_ms']} | {a_s['p95_ms']} | "
            f"{a_s['p99_ms']} | {a_s['rps']} | < 3,500 ms |",
            "",
            "## Bottleneck Analysis",
            "- CPU-bound `OrderPulseNet` inference runs inside `asyncio.to_thread` so the "
            "FastAPI event loop remains unblocked under 50 concurrent users.",
            "- In the agent graph, `predict_order_risk` and `get_order_timeline` execute "
            "concurrently via `asyncio.gather`, while repeated policy lookups hit `@ttl_cache`.",
            "- Under remote LLM providers, network RTT dominates P95 latency; the 2.5 s "
            "`asyncio.wait_for` timeout guarantees bounded tail latency via Layer 5 fallback.",
            "",
        ]
    )
    (rep_dir / "load_test.md").write_text(md, encoding="utf-8")
    (rep_dir / "load_test.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    logger.info(
        "Load test complete | risk P95=%.2f ms | agent P95=%.2f ms", r_s["p95_ms"], a_s["p95_ms"]
    )
    return summary


def main() -> None:
    """CLI entrypoint for ``python -m orderpulse.evaluation.load_test``."""
    asyncio.run(run_load_test())


if __name__ == "__main__":
    main()
