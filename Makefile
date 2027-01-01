PYTHON ?= python

.PHONY: data train index eval drift loadtest report serve test lint typecheck all

data:
	$(PYTHON) -m orderpulse.features.pipeline

train:
	$(PYTHON) -m orderpulse.models.train

index:
	$(PYTHON) -m orderpulse.rag.index

eval:
	$(PYTHON) -m orderpulse.evaluation.agent_eval

drift:
	$(PYTHON) -m orderpulse.evaluation.drift

loadtest:
	$(PYTHON) -m orderpulse.evaluation.load_test

report:
	$(PYTHON) -m orderpulse.evaluation.final_report

serve:
	$(PYTHON) -m uvicorn orderpulse.api.main:app --host 0.0.0.0 --port 8000

test:
	$(PYTHON) -m pytest -q --cov=orderpulse --cov-report=term-missing

lint:
	$(PYTHON) -m ruff check orderpulse tests
	$(PYTHON) -m ruff format --check orderpulse tests

typecheck:
	$(PYTHON) -m mypy --strict orderpulse/

all: data train index eval drift loadtest report test lint typecheck
