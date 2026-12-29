# Zomato OrderPulse — Delivery Risk Intelligence & Autonomous Order-Resolution Agent

OrderPulse combines a vectorised Pandas feature pipeline, a multi-input PyTorch risk model (`OrderPulseNet`), a hybrid policy RAG index (`FAISS` + `BM25`), and a guardrailed resolution agent behind an async FastAPI service.

> **Current Status: Day 1 (Week 1 — 25% Milestone Complete)** — Data ingestion, cleaning, seeded enrichment, 12 policy SOP files (41 clauses), leak-free rolling & `merge_asof` features, `FeaturePipeline`, memory optimisation (`≥ 60%` reduction), EDA notebook, and unit/leakage tests.

## Quickstart (< 5 Commands)

```bash
# 1. Create virtual environment & install Week 1 + dev dependencies
python -m venv venv
venv\Scripts\Activate.ps1        # macOS/Linux: source venv/bin/activate
pip install -e ".[dev]"

# 2. Place Kaggle Food Delivery Dataset at data/raw/orders_base.csv, then run pipeline
python -m orderpulse.features.pipeline
# (Or smoke-test without Kaggle CSV: python -m orderpulse.features.pipeline --synthetic 5000)

# 3. Run unit tests, coverage, lint, and strict typing
pytest -q --cov=orderpulse --cov-report=term-missing
ruff check orderpulse tests && mypy --strict orderpulse/
```

## 4-Day / 4-Week Milestone Status
- [x] **Day 1 / Week 1 (25%):** Data loaders + `iter_ping_chunks()`, cleaning & Pydantic validation, seeded `enrich.py`, 12 policy SOPs in `data/policies/`, vectorised Haversine/cosine maths, `closed='left'` rolling windows & `merge_asof`, `FeaturePipeline`, time-based split, `notebooks/01_eda.ipynb`, `reports/week1.md`.
- [ ] **Day 2 / Week 2 (50%):** LightGBM/linear baselines, cached MiniLM kitchen-note embeddings, `OrderDataset`, `OrderPulseNet`, `Trainer`, Huber/WBCE loss sweeps, `TemperatureScaler` calibration, `Cost(τ)` threshold, `ModelRegistry`.
- [ ] **Day 3 / Week 3 (75%):** FAISS + BM25 `HybridRetriever`, 4 Pydantic-typed tools, LangGraph agent + `RefundCeilingGuard` + `InjectionGuard` + deterministic fallback, 220-case eval suite.
- [ ] **Day 4 / Week 4 (100%):** `core/protocols.py` + `core/decorators.py`, async FastAPI + streaming endpoint, 50-user load test, PSI drift check, Dockerfile, final report.

## Dataset
- **Kaggle Food Delivery Dataset (Gaurav Malik):** https://www.kaggle.com/datasets/gauravmalik26/food-delivery-dataset (save as `data/raw/orders_base.csv`, gitignored).
