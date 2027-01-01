# OrderPulse — Week 3 (Day 3) Policy RAG & Agentic Workflow Gate Report

## 1. Architecture Shipped
- **Policy RAG (`orderpulse/rag/`):** Clause-level Markdown chunker (41 clauses across 12 SOPs), L2-normalised 384-d embeddings, `FAISS IndexFlatIP` + `BM25` `HybridRetriever` with `@ttl_cache(300)`.
- **Agent Graph (`orderpulse/agent/`):** 6-node LangGraph state machine (`intake -> investigate -> retrieve -> decide -> guardrail -> execute`) with concurrent `asyncio.gather(predict_order_risk, get_order_timeline)`, 4 whitelisted Pydantic tools, and `max_steps = 6`.
- **6-Layer Guardrails (`orderpulse/agent/guardrails.py`):** PII redaction, `InjectionGuard` (regex + >0.82 cosine + 1,000 char cap), `RefundCeilingGuard` (deterministic cap), `OutputGuard`, Layer 5 fallback (`2.5 s` timeout), and append-only `AuditLog`.

## 2. Gate-Check Verification Summary
- **Retrieval Quality:** Recall@3 = **0.9833** (target >= 0.90) at `alpha = 0.0`, P95 = **2.35 ms** (< 150 ms).
- **Tool-Call Accuracy:** **93.3%** on 120-case set.
- **Refund Leakage:** **INR 0** (zero cap violations).
- **Injection Defence:** **100.0%** blocked.
- **Detailed Reports:** See `reports/agent_eval_v1.md` and `reports/agent_traces.md`.
