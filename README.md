# Zomato OrderPulse — Delivery Risk Intelligence & Autonomous Order-Resolution Agent

OrderPulse is an end-to-end production-shaped system combining:
1. **Data & Feature Layer (`orderpulse/data/`, `orderpulse/features/`):** Vectorised Pandas pipeline (zero row-wise loops), `closed='left'` rolling 30-min kitchen load & 60-min zone density, backward `merge_asof` rider telemetry, `>= 60%` memory reduction, and chronological 70/15/15 splitting.
2. **Prediction Layer (`orderpulse/models/`):** Multi-input, two-head PyTorch `OrderPulseNet` (entity embeddings with `<UNK>=0`, 32 standardized dense features, cached MiniLM 384-d kitchen notes), Huber + weighted BCE loss sweeps, `TemperatureScaler` calibration, cost-based threshold `tau*`, and versioned `ModelRegistry`.
3. **Policy RAG & Agent Layer (`orderpulse/rag/`, `orderpulse/agent/`):** 12 Zomato SOPs (`41` clauses), L2-normalised `FAISS IndexFlatIP` + `BM25` `HybridRetriever`, 6-node LangGraph state machine, 4 whitelisted Pydantic tools, Strategy `ActionExecutor`s, and 6-layer guardrails (`InjectionGuard`, `RefundCeilingGuard`, `OutputGuard`, PII redaction, 2.5 s deterministic fallback, append-only `AuditLog`).
4. **Serving & QA (`orderpulse/api/`, `Dockerfile`):** Async FastAPI (`/v1/risk/score`, `/v1/agent/resolve`, `/v1/agent/resolve/stream`, `/v1/health`) with `lifespan` + `Depends`, 50-user async load test, PSI drift check, `ruff`, `mypy --strict`, and `>= 80%` test coverage.

## Quickstart (< 5 Commands)

```bash
# 1. Create venv & install all extras
python -m venv venv && venv\Scripts\Activate.ps1
pip install -e ".[ml,agent,dev]"

# 2. Place Kaggle orders_base.csv in data/raw/, then run full pipeline -> train -> eval
python -m orderpulse.features.pipeline
python -m orderpulse.models.train && python -m orderpulse.rag.index
python -m orderpulse.evaluation.agent_eval && python -m orderpulse.evaluation.load_test

# 3. Verify quality gates & start FastAPI server
pytest -q --cov=orderpulse && ruff check orderpulse tests && mypy --strict orderpulse/
uvicorn orderpulse.api.main:app --host 0.0.0.0 --port 8000
```

## Docker

```bash
docker compose up --build
```

## Reports & Evaluation Artifacts
- `reports/week1.md` — Data cleaning, leakage guard, memory savings, and `notebooks/01_eda.ipynb`
- `reports/week2.md` & `reports/week2_experiments.csv` — 13-run baseline/loss/ablation matrix, calibration, cost savings, and 5 figures
- `reports/week3.md`, `reports/agent_eval_v1.md`, `reports/agent_traces.md` — 60 RAG queries, 120 agent cases, 40 prompt-injection attacks, and 5 annotated traces
- `reports/load_test.md` & `reports/final_report.md` — 50-concurrent-user latency percentiles, PSI drift, and end-to-end scorecard
