"""Unit tests for SOP chunking, PolicyIndex save/load, HybridRetriever, and RAG eval."""

from __future__ import annotations

import asyncio
import tempfile
import unittest
from pathlib import Path

from orderpulse.config import ROOT_DIR
from orderpulse.evaluation.build_eval_sets import write_all_eval_sets
from orderpulse.evaluation.rag_eval import evaluate_rag
from orderpulse.rag.chunker import load_policy_corpus
from orderpulse.rag.embedder import PolicyEmbedder
from orderpulse.rag.index import PolicyIndex
from orderpulse.rag.retriever import HybridRetriever


class TestHybridPolicyRAG(unittest.TestCase):
    """Verify clause chunking, index persistence, hybrid scoring, and Recall@3 >= 0.90."""

    def test_load_policy_corpus_reads_all_12_sops_and_key_clauses(self) -> None:
        chunks = load_policy_corpus(ROOT_DIR / "data" / "policies")
        self.assertGreaterEqual(len(chunks), 40)
        ids = {c.clause_id for c in chunks}
        for required in ("CX-REF-2.3", "GOLD-1.4", "FRAUD-3.1", "FRAUD-3.3", "ESC-1.2"):
            self.assertIn(required, ids)

    def test_index_save_load_and_hybrid_search_filters(self) -> None:
        emb = PolicyEmbedder(use_sentence_transformers=False)
        idx = PolicyIndex.build(ROOT_DIR / "data" / "policies", embedder=emb)
        with tempfile.TemporaryDirectory() as td:
            idx.save(td)
            loaded = PolicyIndex.load(td)
            self.assertEqual(len(loaded.chunks), len(idx.chunks))

            retriever = HybridRetriever(index=loaded, embedder=emb, alpha=0.5)
            gold_res = asyncio.run(
                retriever.search("Gold delay cap", k=3, filters={"section": "gold"})
            )
            self.assertTrue(len(gold_res) > 0)
            self.assertTrue(all(c.section == "gold" for c in gold_res))
            cached_res = asyncio.run(
                retriever.search("Gold delay cap", k=3, filters={"section": "gold"})
            )
            self.assertEqual(gold_res, cached_res)

    def test_rag_eval_alpha_sweep_meets_recall_at_3_gate(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            paths = write_all_eval_sets(Path(td))
            retriever = HybridRetriever.from_policies_dir(
                ROOT_DIR / "data" / "policies", use_sentence_transformers=False
            )
            summary = evaluate_rag(retriever, queries_path=paths["rag"])
            self.assertEqual(summary["num_queries"], 60)
            self.assertGreaterEqual(summary["best_recall_at_3"], 0.90)
            self.assertLess(summary["p95_latency_ms"], 150.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
