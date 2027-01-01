"""HybridRetriever combining L2-normalised cosine similarity and BM25 (Section 5.2 & Day 12)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from orderpulse.core.decorators import log_execution_latency, ttl_cache
from orderpulse.core.protocols import PolicyChunk
from orderpulse.rag.embedder import PolicyEmbedder
from orderpulse.rag.index import PolicyIndex


class HybridRetriever:
    """Hybrid dense + lexical retriever implementing ``Retriever`` protocol."""

    def __init__(
        self,
        index: PolicyIndex,
        embedder: PolicyEmbedder | None = None,
        alpha: float = 0.65,
    ) -> None:
        """Initialize retriever with policy index, query embedder, and blending weight."""
        if not 0.0 <= alpha <= 1.0:
            raise ValueError("alpha must be in [0.0, 1.0]")
        self.index = index
        use_st = index.embedder_backend != "hashed_bilingual"
        self.embedder = (
            embedder if embedder is not None else PolicyEmbedder(use_sentence_transformers=use_st)
        )
        self.alpha = float(alpha)

    @classmethod
    def from_policies_dir(
        cls,
        policies_dir: str | Path,
        alpha: float = 0.65,
        use_sentence_transformers: bool = True,
    ) -> HybridRetriever:
        """Convenience constructor building an index directly from ``data/policies/``."""
        embedder = PolicyEmbedder(use_sentence_transformers=use_sentence_transformers)
        index = PolicyIndex.build(policies_dir, embedder=embedder)
        return cls(index=index, embedder=embedder, alpha=alpha)

    @property
    def valid_clause_ids(self) -> set[str]:
        """Return the set of all valid clause IDs present in the index."""
        return set(self.index.clause_map.keys())

    def get_clause(self, clause_id: str) -> PolicyChunk | None:
        """Look up a single policy clause by exact ``clause_id``."""
        return self.index.clause_map.get(clause_id)

    def search_sync(
        self,
        query: str,
        k: int = 5,
        filters: dict[str, str] | None = None,
        alpha_override: float | None = None,
        is_gold: bool = False,
    ) -> list[PolicyChunk]:
        """Synchronous hybrid search supporting section filters, Gold boost, and alpha sweep."""
        alpha = self.alpha if alpha_override is None else float(alpha_override)
        q_vec = self.embedder.encode([query])[0]
        cos_scores = self.index.dense_scores(q_vec)
        bm25_raw = self.index.bm25_scores(query)

        b_min = float(np.min(bm25_raw)) if len(bm25_raw) > 0 else 0.0
        b_max = float(np.max(bm25_raw)) if len(bm25_raw) > 0 else 0.0
        if b_max > b_min:
            bm25_norm = (bm25_raw - b_min) / (b_max - b_min)
        else:
            bm25_norm = np.zeros_like(bm25_raw)

        cos_norm = np.clip((cos_scores + 1.0) * 0.5, 0.0, 1.0)
        combined = alpha * cos_norm + (1.0 - alpha) * bm25_norm

        section_filter = filters.get("section") if filters else None
        scored: list[tuple[float, PolicyChunk]] = []
        for idx, chunk in enumerate(self.index.chunks):
            if section_filter and chunk.section != section_filter:
                continue
            score = float(combined[idx])
            if is_gold and chunk.section == "gold":
                score += 0.08
            scored.append((score, chunk))

        scored.sort(key=lambda item: item[0], reverse=True)
        return [
            PolicyChunk(
                clause_id=c.clause_id,
                section=c.section,
                title=c.title,
                text=c.text,
                max_credit_inr=c.max_credit_inr,
                score=round(s, 4),
            )
            for s, c in scored[:k]
        ]

    @log_execution_latency
    @ttl_cache(ttl_seconds=300.0)
    async def search(
        self,
        query: str,
        k: int = 5,
        filters: dict[str, str] | None = None,
    ) -> list[PolicyChunk]:
        """Async ``Retriever`` interface with TTL caching and latency logging."""
        is_gold = bool(filters and filters.get("is_gold") == "true")
        clean_filters = (
            {fk: fv for fk, fv in filters.items() if fk != "is_gold"} if filters else None
        )
        return self.search_sync(query=query, k=k, filters=clean_filters, is_gold=is_gold)
