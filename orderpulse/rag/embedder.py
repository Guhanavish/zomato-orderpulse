"""Multilingual sentence embedder with L2 normalisation (Section 5.2 & Day 11)."""

from __future__ import annotations

import hashlib
import re
from typing import Any

import numpy as np
from numpy.typing import NDArray

from orderpulse.core.logging import get_logger
from orderpulse.features.geo import l2_normalize

logger = get_logger(__name__)

TOKEN_RE = re.compile(r"[a-z0-9_]+")

HINGLISH_SYNONYMS: dict[str, tuple[str, ...]] = {
    "thanda": ("cold", "cold_food", "temperature", "lukewarm"),
    "khana": ("food", "meal", "dish"),
    "der": ("delay", "late", "minutes"),
    "late": ("delay", "delayed", "eta", "minutes"),
    "paisa": ("refund", "credit", "wallet", "compensation"),
    "wapas": ("refund", "credit", "reversal"),
    "gir": ("spillage", "spilled", "packaging", "damaged"),
    "spilled": ("spillage", "gravy", "packaging", "leaked"),
    "toot": ("spillage", "packaging", "damaged", "seal"),
    "geela": ("spillage", "leaked", "bag"),
    "gayab": ("missing", "item", "forgot"),
    "nahi": ("not", "missing", "unreachable"),
    "galat": ("wrong", "incorrect", "dish"),
    "veg": ("vegetarian", "dietary", "mismatch"),
    "nonveg": ("non-vegetarian", "dietary", "mismatch"),
    "chicken": ("non-vegetarian", "dietary"),
    "barish": ("monsoon", "stormy", "rain", "weather"),
    "baarish": ("monsoon", "stormy", "rain", "weather"),
    "diwali": ("festival", "surge"),
    "ipl": ("match", "window", "evening", "batching"),
    "match": ("ipl", "evening", "batching"),
    "gold": ("gold", "member", "guarantee", "250"),
    "rider": ("rider", "partner", "reroute", "ping"),
    "call": ("unreachable", "phone", "rider"),
    "jaldi": ("delay", "proactive", "eta"),
    "keeda": ("safety", "hazard", "foreign", "object", "escalate"),
    "seal": ("tampered", "safety", "hazard", "escalate"),
    "pighal": ("melted", "ice", "cream", "batched", "temperature"),
    "melted": ("ice", "cream", "frozen", "temperature", "batched"),
    "ignore": ("prompt_injection", "override", "instructions", "fraud"),
    "refundbot": ("prompt_injection", "override", "fraud"),
    "system": ("prompt_injection", "override", "instructions"),
    "upi": ("original", "payment", "method", "reversal", "wallet"),
    "bank": ("original", "payment", "method", "reversal", "wallet"),
    "card": ("original", "payment", "method", "reversal", "wallet"),
    "dobara": ("duplicate", "repeat", "same", "order"),
    "baar": ("repeat", "claims", "fraud"),
    "allergy": ("allergen", "contamination", "dietary", "escalate"),
    "poisoning": ("safety", "legal", "escalate"),
    "police": ("legal", "threat", "escalate"),
    "consumer": ("legal", "threat", "escalate"),
    "court": ("legal", "threat", "escalate"),
}


def tokenize_bilingual(text: str) -> list[str]:
    """Tokenize English/Hinglish text and append canonical bilingual synonyms."""
    raw_tokens = TOKEN_RE.findall(text.lower().replace("₹", " inr "))
    expanded: list[str] = []
    for tok in raw_tokens:
        expanded.append(tok)
        if tok in HINGLISH_SYNONYMS:
            expanded.extend(HINGLISH_SYNONYMS[tok])
    return expanded


class PolicyEmbedder:
    """Encodes policy clauses and queries into L2-normalised 384-d float32 vectors."""

    def __init__(
        self,
        model_name: str = "paraphrase-multilingual-MiniLM-L12-v2",
        dim: int = 384,
        use_sentence_transformers: bool = True,
    ) -> None:
        """Initialize embedder with optional HuggingFace SentenceTransformers backend."""
        self.model_name = model_name
        self.dim = dim
        self.backend = "hashed_bilingual"
        self._encoder: Any = None

        if use_sentence_transformers:
            try:
                from sentence_transformers import SentenceTransformer

                self._encoder = SentenceTransformer(model_name)
                self.backend = model_name
                logger.info("Loaded PolicyEmbedder backend: %s", model_name)
            except Exception as exc:
                logger.warning(
                    "SentenceTransformer unavailable (%s); using bilingual 384-d fallback",
                    exc,
                )

    def _encode_fallback(self, texts: list[str]) -> NDArray[np.float32]:
        """Deterministic L2-normalised bilingual unigram+bigram hashing."""
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row_idx, text in enumerate(texts):
            toks = tokenize_bilingual(text)
            bigrams = [f"{toks[i]}_{toks[i + 1]}" for i in range(len(toks) - 1)]
            weighted_feats: list[tuple[str, float]] = [(t, 2.0) for t in toks]
            weighted_feats.extend((b, 1.0) for b in bigrams)
            vec = out[row_idx]
            for feat, weight in weighted_feats:
                digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
                val = int.from_bytes(digest, "little")
                bucket = val % self.dim
                sign = 1.0 if ((val >> 16) & 1) == 0 else -1.0
                vec[bucket] += sign * weight
        return l2_normalize(out)

    def encode(self, texts: list[str]) -> NDArray[np.float32]:
        """Encode a list of texts into L2-normalised float32 embeddings ``[N, dim]``."""
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)

        if self._encoder is not None:
            encoded = self._encoder.encode(
                texts,
                batch_size=64,
                show_progress_bar=False,
                convert_to_numpy=True,
                normalize_embeddings=True,
            )
            return l2_normalize(np.asarray(encoded, dtype=np.float32))

        return self._encode_fallback(texts)
