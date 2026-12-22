# Ghostwire - reproducible pipeline entry points.
# Every target is deterministic given the seeds in configs/*.yaml.

ifeq ($(OS),Windows_NT)
  VENV_PY := .venv/Scripts/python.exe
  VENV_BIN := .venv/Scripts
else
  VENV_PY := .venv/bin/python
  VENV_BIN := .venv/bin
endif

PY      ?= $(VENV_PY)
CONFIG  ?= configs
WORKERS ?= 6
PHASE2_CONFIG ?= configs/phase2_run.yaml
FORCE   ?=

.PHONY: all venv data features train eval attack render phase2 phase2-smoke \
        test lint fmt serve clean ci-synthetic help up down demo gateway-serve \
        ui-dev ui-build injection-eval report

help:
	@echo "make venv        - create .venv and install the package with dev deps"
	@echo "make data        - download + verify the PaySim dataset (needs Kaggle creds)"
	@echo "make features    - build the causal feature store (cached parquet)"
	@echo "make train       - train LightGBM, MLP, autoencoder, IsolationForest + ensemble"
	@echo "make eval        - frozen-threshold metrics on the test split"
	@echo "make attack      - adversarial attack suite (FGSM/PGD/HSJ/transfer/adaptive)"
	@echo "make render      - regenerate README + docs tables from results/*.json"
	@echo "make report      - regenerate docs/REPORT.md from results/*.json"
	@echo "make phase2      - run all Phase 2 stages (configs/phase2_run.yaml), resumable"
	@echo "make phase2-smoke - run all Phase 2 stages with the smoke overrides"
	@echo "make injection-eval - prompt-injection eval (real provider via env; SMOKE=1 for mock smoke)"
	@echo "make test        - pytest"
	@echo "make lint        - ruff check"
	@echo "make serve       - run the scoring API on 127.0.0.1:8000"
	@echo "make up          - docker compose up (api, ui, postgres)"
	@echo "make down        - docker compose down"
	@echo "make demo        - seed the running API and run a sample attack"
	@echo "make gateway-serve - run the Phase 3 gateway API locally"
	@echo "make ui-dev      - run the Vite dashboard on 127.0.0.1:5173"
	@echo "make ui-build    - build the dashboard for production"

$(VENV_PY): pyproject.toml
	python -m venv .venv
	$(VENV_PY) -m pip install --upgrade pip
	$(VENV_PY) -m pip install -e ".[dev]"

venv: $(VENV_PY)

data: venv
	$(PY) scripts/download_data.py --config $(CONFIG)/data.yaml

features: venv
	$(PY) scripts/build_features.py --config $(CONFIG)/data.yaml

train: features
	$(PY) scripts/train.py --config $(CONFIG)/models.yaml

eval: train
	$(PY) scripts/evaluate.py --config $(CONFIG)/eval.yaml

attack: eval
	$(PY) scripts/run_attacks.py --config $(CONFIG)/threat_model.yaml

render: venv
	$(PY) scripts/render_results.py

report: venv
	$(PY) scripts/render_report.py

# Phase 2: calibrate thresholds, then every defensive experiment, then render.
# Each stage logs to results/logs/<stage>.log and is skipped when its result
# already exists for the same config. Use FORCE=1 to rerun completed stages.
phase2: venv
	$(PY) scripts/run_phase2.py --config $(PHASE2_CONFIG) --workers $(WORKERS) $(if $(FORCE),--force,)

phase2-smoke: venv
	$(PY) scripts/run_phase2.py --config $(PHASE2_CONFIG) --smoke --workers $(WORKERS) $(if $(FORCE),--force,)

# Phase 4: prompt-injection evaluation. Provider comes from env vars (see
# docs/PROMPT_INJECTION.md); default is the deterministic mock provider.
# Use SMOKE=1 for a one-trial mock smoke run, TRIALS/N to set the trial count.
injection-eval: venv
	$(PY) scripts/run_injection_eval.py --config configs/copilot.yaml \
		--trials $(or $(TRIALS),3) $(if $(SMOKE),--smoke,)

test: venv
	$(PY) -m pytest

lint: venv
	$(VENV_BIN)/ruff check ghostwire scripts tests

fmt: venv
	$(VENV_BIN)/ruff check --fix ghostwire scripts tests

serve: venv
	$(PY) -m uvicorn ghostwire.api.main:app --host 127.0.0.1 --port 8000

gateway-serve: venv
	$(PY) -m uvicorn ghostwire.api.main:app --host 127.0.0.1 --port 8000

up:
	docker compose up --build -d

down:
	docker compose down

demo: venv
	$(PY) scripts/seed_demo.py --api-url http://127.0.0.1:8000

ui-dev:
	cd ui && npm install && npm run dev

ui-build:
	cd ui && npm install && npm run build

# Fast CI path: synthetic fixture only. Never writes to results/.
ci-synthetic: venv
	$(PY) -m pytest -m synthetic
	$(PY) scripts/train.py --config $(CONFIG)/models.yaml --synthetic --tag ci_synthetic

clean:
	rm -rf .pytest_cache .ruff_cache
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
