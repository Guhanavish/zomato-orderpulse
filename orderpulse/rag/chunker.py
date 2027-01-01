"""Clause-level Markdown chunker for Zomato SOP policy files (Section 4.2 & Day 11)."""

from __future__ import annotations

import re
from pathlib import Path

from orderpulse.core.logging import get_logger
from orderpulse.core.protocols import PolicyChunk

logger = get_logger(__name__)

SECTION_RE = re.compile(r"^section:\s*([a-zA-Z0-9_]+)\s*$", re.IGNORECASE)
CLAUSE_HEADER_RE = re.compile(r"^##\s+([A-Z]+-[A-Z]*-?\d+(?:\.\d+)?)\s+(.*)$")
MAX_CREDIT_RE = re.compile(r"^max_credit_inr:\s*([0-9]+(?:\.[0-9]+)?)\s*$", re.IGNORECASE)


def chunk_policy_file(path: Path) -> list[PolicyChunk]:
    """Parse one Markdown SOP file into clause-level ``PolicyChunk`` records."""
    lines = path.read_text(encoding="utf-8").splitlines()
    section = "refund"
    chunks: list[PolicyChunk] = []

    current_id: str | None = None
    current_title = ""
    current_body: list[str] = []
    current_cap: float | None = None

    def _flush() -> None:
        if current_id is None:
            return
        body_text = " ".join(part.strip() for part in current_body if part.strip())
        full_text = f"{current_id} {current_title}: {body_text}".strip()
        chunks.append(
            PolicyChunk(
                clause_id=current_id,
                section=section,
                title=current_title.strip(),
                text=full_text,
                max_credit_inr=current_cap,
                score=0.0,
            )
        )

    for raw_line in lines:
        line = raw_line.strip()
        sec_m = SECTION_RE.match(line)
        if sec_m and current_id is None:
            section = sec_m.group(1).lower()
            continue

        hdr_m = CLAUSE_HEADER_RE.match(line)
        if hdr_m:
            _flush()
            current_id = hdr_m.group(1).strip()
            current_title = hdr_m.group(2).strip()
            current_body = []
            current_cap = None
            continue

        cap_m = MAX_CREDIT_RE.match(line)
        if cap_m and current_id is not None:
            current_cap = float(cap_m.group(1))
            continue

        if current_id is not None and line:
            current_body.append(line)

    _flush()
    return chunks


def load_policy_corpus(policies_dir: str | Path) -> list[PolicyChunk]:
    """Load and chunk every Markdown SOP file in ``policies_dir`` in deterministic order."""
    pol_path = Path(policies_dir)
    if not pol_path.exists():
        raise FileNotFoundError(f"Policy corpus directory not found: {pol_path}")

    md_files = sorted(pol_path.glob("*.md"))
    if not md_files:
        raise FileNotFoundError(f"No Markdown SOP files found in {pol_path}")

    all_chunks: list[PolicyChunk] = []
    for md_file in md_files:
        all_chunks.extend(chunk_policy_file(md_file))

    logger.info("Loaded %d policy clauses from %d SOP files", len(all_chunks), len(md_files))
    return all_chunks
