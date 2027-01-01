"""FAISS IndexFlatIP + BM25 policy index builder and loader (Section 5.2 & Day 11)."""

from __future__ import annotations

import argparse
import json
import math
import pickle
from collections import Counter
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from orderpulse.config import get_settings
from orderpulse.core.logging import get_logger
from orderpulse.core.protocols import PolicyChunk
from orderpulse.features.geo import l2_normalize
from orderpulse.rag.chunker import load_policy_corpus
from orderpulse.rag.embedder import PolicyEmbedder, tokenize_bilingual

logger = get_logger(__name__)


class SimpleBM25:
    """Pure-Python BM25Okapi fallback matching ``rank_bm25.BM25Okapi`` scoring."""

    def __init__(self, corpus_tokens: list[list[str]], k1: float = 1.5, b: float = 0.75) -> None:
        """Pre-compute document frequencies and IDF weights."""
        self.k1 = k1
        self.b = b
        self.doc_freqs: list[Counter[str]] = [Counter(doc) for doc in corpus_tokens]
        self.doc_lens: list[int] = [len(doc) for doc in corpus_tokens]
        self.avgdl: float = sum(self.doc_lens) / max(len(self.doc_lens), 1)
        self.n_docs: int = len(corpus_tokens)

        df_map: Counter[str] = Counter()
        for doc in self.doc_freqs:
            for term in doc:
                df_map[term] += 1

        self.idf: dict[str, float] = {
            term: math.log((self.n_docs - freq + 0.5) / (freq + 0.5) + 1.0)
            for term, freq in df_map.items()
        }

    def get_scores(self, query_tokens: list[str]) -> NDArray[np.float64]:
        """Score every document against ``query_tokens``."""
        scores = np.zeros(self.n_docs, dtype=np.float64)
        for idx, freqs in enumerate(self.doc_freqs):
            dl = self.doc_lens[idx]
            norm_len = self.k1 * (1.0 - self.b + self.b * dl / max(self.avgdl, 1e-6))
            s = 0.0
            for tok in query_tokens:
                tf = freqs.get(tok, 0)
                if tf > 0:
                    idf_val = self.idf.get(tok, 0.0)
                    s += idf_val * (tf * (self.k1 + 1.0)) / (tf + norm_len)
            scores[idx] = s
        return scores


class PolicyIndex:
    """Stores L2-normalised policy embeddings (FAISS IndexFlatIP), BM25, and chunk metadata."""

    def __init__(
        self,
        chunks: list[PolicyChunk],
        embeddings: NDArray[np.float32],
        bm25: Any,
        faiss_index: Any | None = None,
        embedder_backend: str = "hashed_bilingual",
    ) -> None:
        """Initialize in-memory policy search structures."""
        self.chunks = chunks
        self.embeddings = l2_normalize(embeddings)
        self.bm25 = bm25
        self.faiss_index = faiss_index
        self.embedder_backend = embedder_backend
        self.clause_map: dict[str, PolicyChunk] = {c.clause_id: c for c in chunks}

    @classmethod
    def build(
        cls,
        policies_dir: str | Path,
        embedder: PolicyEmbedder | None = None,
        use_sentence_transformers: bool = True,
    ) -> PolicyIndex:
        """Chunk SOPs, embed, L2-normalise, and build FAISS IndexFlatIP + BM25 index."""
        chunks = load_policy_corpus(policies_dir)
        emb = (
            embedder
            if embedder is not None
            else PolicyEmbedder(use_sentence_transformers=use_sentence_transformers)
        )
        texts = [c.text for c in chunks]
        vectors = l2_normalize(emb.encode(texts))

        tokenized = [tokenize_bilingual(t) for t in texts]
        bm25_obj: Any
        try:
            from rank_bm25 import BM25Okapi

            bm25_obj = BM25Okapi(tokenized)
        except ImportError:
            bm25_obj = SimpleBM25(tokenized)

        faiss_idx: Any = None
        try:
            import faiss

            faiss_idx = faiss.IndexFlatIP(int(vectors.shape[1]))
            faiss_idx.add(np.ascontiguousarray(vectors, dtype=np.float32))
        except ImportError:
            logger.info("faiss-cpu unavailable; using exact NumPy inner product on L2 vectors")

        return cls(
            chunks=chunks,
            embeddings=vectors,
            bm25=bm25_obj,
            faiss_index=faiss_idx,
            embedder_backend=emb.backend,
        )

    def dense_scores(self, query_vec: NDArray[np.float32]) -> NDArray[np.float64]:
        """Compute exact cosine similarity via inner product on L2-normalised vectors."""
        q = l2_normalize(query_vec).reshape(1, -1)
        if self.faiss_index is not None:
            k = len(self.chunks)
            dists, idxs = self.faiss_index.search(np.ascontiguousarray(q, dtype=np.float32), k)
            out = np.zeros(k, dtype=np.float64)
            for pos, score in zip(idxs[0], dists[0], strict=True):
                if 0 <= int(pos) < k:
                    out[int(pos)] = float(score)
            return out
        dots: NDArray[np.float64] = (self.embeddings @ q[0]).astype(np.float64)
        return dots

    def bm25_scores(self, query: str) -> NDArray[np.float64]:
        """Compute BM25 lexical scores for ``query`` across all policy chunks."""
        tokens = tokenize_bilingual(query)
        raw = self.bm25.get_scores(tokens)
        return np.asarray(raw, dtype=np.float64)

    def save(self, index_dir: str | Path) -> Path:
        """Persist ``faiss.index``, ``bm25.pkl``, and ``chunks.parquet`` under ``index_dir``."""
        out_dir = Path(index_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        np.save(out_dir / "embeddings.npy", self.embeddings)
        if self.faiss_index is not None:
            try:
                import faiss

                faiss.write_index(self.faiss_index, str(out_dir / "faiss.index"))
            except Exception as exc:
                logger.warning("Failed writing faiss.index: %s", exc)
        else:
            (out_dir / "faiss.index").write_bytes(self.embeddings.tobytes())

        with (out_dir / "bm25.pkl").open("wb") as fh:
            pickle.dump(self.bm25, fh, protocol=pickle.HIGHEST_PROTOCOL)

        records = [
            {
                "clause_id": c.clause_id,
                "section": c.section,
                "title": c.title,
                "text": c.text,
                "max_credit_inr": c.max_credit_inr,
                "embedding": vec.tolist(),
            }
            for c, vec in zip(self.chunks, self.embeddings, strict=True)
        ]
        df = pd.DataFrame(records)
        try:
            df.to_parquet(out_dir / "chunks.parquet", index=False)
        except ImportError:
            (out_dir / "chunks.json").write_text(
                json.dumps(records, indent=2) + "\n", encoding="utf-8"
            )

        meta = {
            "num_clauses": len(self.chunks),
            "dim": int(self.embeddings.shape[1]),
            "embedder_backend": self.embedder_backend,
        }
        (out_dir / "index_meta.json").write_text(
            json.dumps(meta, indent=2) + "\n", encoding="utf-8"
        )
        logger.info("Saved policy index (%d clauses) to %s", len(self.chunks), out_dir)
        return out_dir

    @classmethod
    def load(cls, index_dir: str | Path) -> PolicyIndex:
        """Load persisted policy index artifacts from ``index_dir``."""
        src = Path(index_dir)
        chunks_pq = src / "chunks.parquet"
        chunks_js = src / "chunks.json"

        records: list[dict[str, Any]]
        if chunks_pq.exists():
            df = pd.read_parquet(chunks_pq)
            records = cast("list[dict[str, Any]]", df.to_dict(orient="records"))
        elif chunks_js.exists():
            records = json.loads(chunks_js.read_text(encoding="utf-8"))
        else:
            raise FileNotFoundError(f"No chunks.parquet or chunks.json found in {src}")

        chunks: list[PolicyChunk] = []
        for rec in records:
            cap = rec.get("max_credit_inr")
            cap_val = None if cap is None or pd.isna(cap) else float(cap)
            chunks.append(
                PolicyChunk(
                    clause_id=str(rec["clause_id"]),
                    section=str(rec["section"]),
                    title=str(rec.get("title", "")),
                    text=str(rec["text"]),
                    max_credit_inr=cap_val,
                    score=0.0,
                )
            )

        embeddings = np.load(src / "embeddings.npy").astype(np.float32)
        with (src / "bm25.pkl").open("rb") as fh:
            bm25_obj = pickle.load(fh)

        faiss_idx: Any = None
        faiss_file = src / "faiss.index"
        if faiss_file.exists():
            try:
                import faiss

                faiss_idx = faiss.read_index(str(faiss_file))
            except Exception:
                faiss_idx = None

        meta_file = src / "index_meta.json"
        backend = "hashed_bilingual"
        if meta_file.exists():
            meta = json.loads(meta_file.read_text(encoding="utf-8"))
            backend = str(meta.get("embedder_backend", backend))

        return cls(
            chunks=chunks,
            embeddings=embeddings,
            bm25=bm25_obj,
            faiss_index=faiss_idx,
            embedder_backend=backend,
        )


def main() -> None:
    """CLI entrypoint for ``python -m orderpulse.rag.index``."""
    parser = argparse.ArgumentParser(description="Build OrderPulse Policy RAG Index.")
    parser.add_argument("--policies", type=str, default=None, help="Policy SOP directory")
    parser.add_argument("--out", type=str, default=None, help="Output index directory")
    parser.add_argument("--no-st", action="store_true", help="Use offline bilingual fallback")
    args = parser.parse_args()

    settings = get_settings()
    pol_dir = Path(args.policies) if args.policies else settings.policies_dir
    out_dir = Path(args.out) if args.out else (settings.artifacts_dir / "index")
    idx = PolicyIndex.build(pol_dir, use_sentence_transformers=not args.no_st)
    idx.save(out_dir)


if __name__ == "__main__":
    main()
