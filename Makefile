PYTHON ?= python

.PHONY: data test lint typecheck eda all

data:
	$(PYTHON) -m orderpulse.features.pipeline

test:
	$(PYTHON) -m pytest -q --cov=orderpulse --cov-report=term-missing

lint:
	$(PYTHON) -m ruff check orderpulse tests
	$(PYTHON) -m ruff format --check orderpulse tests

typecheck:
	$(PYTHON) -m mypy --strict orderpulse/

eda:
	$(PYTHON) -m jupyter nbconvert --to notebook --execute --inplace notebooks/01_eda.ipynb

# Week 2-4 targets wired incrementally
train:
	@echo "Scheduled for Day 2 (Week 2 PyTorch pipeline)"

eval:
	@echo "Scheduled for Day 3 (Week 3 RAG & Agent evaluation)"

serve:
	@echo "Scheduled for Day 4 (Week 4 FastAPI service)"

all: data test lint typecheck
