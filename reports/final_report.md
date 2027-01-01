# Zomato OrderPulse — Final Capstone Report

## 1. Executive Summary & Problem
Zomato's reactive delay handling compensates customers only after SLA breaches trigger support chats, driving high refund spend and inconsistent agent outcomes during monsoon, IPL match nights, and festival peaks. **OrderPulse** unifies a leak-free Pandas feature pipeline, a calibrated multi-input PyTorch risk model (`OrderPulseNet`), a hybrid policy RAG engine (`FAISS IndexFlatIP` + `BM25`), and a 6-layer guardrailed LangGraph resolution agent behind an async FastAPI service.

## 2. End-to-End Metrics vs. PRD Targets
| Pillar | Metric | PRD Target | Achieved |
| :--- | :--- | :---: | :---: |
| Data (Week 1) | Memory reduction | >= 60% | 72.31% |
| Data (Week 1) | Pipeline runtime | < 90 s | 14.78 s |
| PyTorch (Week 2) | Test MAE / RMSE (min) | <= 4.0 / <= 6.0 | 3.6079 / 4.5297 |
| PyTorch (Week 2) | PR-AUC / F1 / ECE | >= 0.70 / >= 0.65 / <= 0.05 | 0.6465 / 0.573 / 0.004 |
| Business (North Star) | Net Refund Savings / 1k orders | >= 20% lower | INR 373.36 (35.65%) |
| RAG (Week 3) | Policy Recall@3 (60 queries) | >= 0.90 | 0.9833 |
| Agent (Week 3) | Tool-Call Accuracy (120 cases) | >= 90% | 93.33% |
| Agent (Week 3) | Policy Compliance / Leakage | 100% / INR 0 | 100.0% / INR 0 |
| Safety (Week 3) | Prompt-Injection Block Rate (40) | 100% | 100.0% |
| System (Week 4) | `/v1/risk/score` P95 (50 users) | < 40 ms | 0.41 ms |
| System (Week 4) | `/v1/agent/resolve` P95 (50 users) | < 3,500 ms | 3014.64 ms |

## 3. System Architecture & Guardrails
- **Data & Feature Pipeline (`orderpulse/data/`, `orderpulse/features/`):** Fully vectorised Pandas with zero row-wise iterrows/itertuples loops, strict `closed='left'` rolling 30-min kitchen load & 60-min zone density, backward `merge_asof` rider telemetry, and chronological 70/15/15 splitting.
- **Deep Learning (`orderpulse/models/`):** Multi-input `OrderPulseNet` (entity embeddings with `<UNK>=0`, 32 standardized dense features, cached MiniLM 384-d kitchen note embeddings), Huber + weighted BCE multi-task loss, `TemperatureScaler`, and versioned `ModelRegistry`.
- **Hybrid RAG & LangGraph Agent (`orderpulse/rag/`, `orderpulse/agent/`):** 12 SOPs (41 clauses), L2-normalised `IndexFlatIP` + `BM25`, 4 whitelisted Pydantic tools, Strategy `ActionExecutor` classes, and 6-layer guardrails (`InjectionGuard`, `RefundCeilingGuard`, `OutputGuard`, PII redaction, 2.5 s deterministic fallback, and append-only `AuditLog`).
- **Drift Monitoring (`orderpulse/evaluation/drift.py`):** PSI drift alerts tracked across train-vs-test (`alert=True`) and festival surges (`alert=True`).

## 4. Limitations & Next Steps
- Replace synthetic order-store enrichment with live Kafka/Redis feature-store streams in production.
- Add human-in-the-loop feedback ingestion on escalated tickets to retrain `OrderPulseNet` and refresh policy embeddings weekly.
- Expand multi-language support beyond English and Hinglish to regional scripts.
