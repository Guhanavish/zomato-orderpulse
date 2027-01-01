"""Policy RAG evaluation suite: alpha sweep, Recall@3, MRR, and P95 latency (Section 5.2)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from orderpulse.config import ROOT_DIR, get_settings
from orderpulse.core.logging import get_logger
from orderpulse.evaluation.build_eval_sets import write_all_eval_sets
from orderpulse.rag.retriever import HybridRetriever

logger = get_logger(__name__)


def evaluate_rag(
    retriever: HybridRetriever,
    queries_path: Path | None = None,
    alphas: tuple[float, ...] = (0.0, 0.5, 0.7, 1.0),
) -> dict[str, Any]:
    """Run ``alpha`` sweep over the 60-query labelled RAG evaluation set (Section 5.2)."""
    q_path = queries_path or (ROOT_DIR / "eval_sets" / "rag_queries.jsonl")
    if not q_path.exists():
        write_all_eval_sets(q_path.parent)

    queries = [json.loads(line) for line in q_path.read_text(encoding="utf-8").splitlines() if line]
    sweep_results: list[dict[str, float]] = []

    for alpha in alphas:
        hits_at_3 = 0
        rr_sum = 0.0
        latencies_ms: list[float] = []

        for item in queries:
            expected = set(item["expected_clauses"])
            t0 = time.perf_counter()
            chunks = retriever.search_sync(
                query=str(item["query"]),
                k=5,
                alpha_override=alpha,
                is_gold="gold" in str(item["query"]).lower(),
            )
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)

            top3_ids = [c.clause_id for c in chunks[:3]]
            if any(cid in expected for cid in top3_ids):
                hits_at_3 += 1

            rr = 0.0
            for rank, chunk in enumerate(chunks, start=1):
                if chunk.clause_id in expected:
                    rr = 1.0 / rank
                    break
            rr_sum += rr

        recall_at_3 = round(hits_at_3 / max(len(queries), 1), 4)
        mrr = round(rr_sum / max(len(queries), 1), 4)
        p95_ms = round(float(np.percentile(latencies_ms, 95)), 2)
        sweep_results.append(
            {
                "alpha": alpha,
                "recall_at_3": recall_at_3,
                "mrr": mrr,
                "p95_latency_ms": p95_ms,
            }
        )

    best = max(sweep_results, key=lambda r: (r["recall_at_3"], r["mrr"]))
    summary: dict[str, Any] = {
        "num_queries": len(queries),
        "embedder_backend": retriever.index.embedder_backend,
        "best_alpha": best["alpha"],
        "best_recall_at_3": best["recall_at_3"],
        "best_mrr": best["mrr"],
        "p95_latency_ms": best["p95_latency_ms"],
        "sweep": sweep_results,
    }
    logger.info(
        "RAG Eval (%d queries) | alpha=%.1f | Recall@3=%.4f | MRR=%.4f | P95=%.2f ms",
        len(queries),
        best["alpha"],
        best["recall_at_3"],
        best["mrr"],
        best["p95_latency_ms"],
    )
    return summary


def main() -> None:
    """CLI entrypoint for ``python -m orderpulse.evaluation.rag_eval``."""
    settings = get_settings()
    retriever = HybridRetriever.from_policies_dir(
        settings.policies_dir, use_sentence_transformers=False
    )
    res = evaluate_rag(retriever)
    out = ROOT_DIR / "reports" / "rag_eval.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
