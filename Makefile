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

.PHONY: all venv data features train eval attack render test lint fmt serve clean \
        ci-synthetic help

help:
	@echo "make venv        - create .venv and install the package with dev deps"
	@echo "make data        - download + verify the PaySim dataset (needs Kaggle creds)"
	@echo "make features    - build the causal feature store (cached parquet)"
	@echo "make train       - train LightGBM, MLP, autoencoder, IsolationForest + ensemble"
	@echo "make eval        - frozen-threshold metrics on the test split"
	@echo "make attack      - adversarial attack suite (FGSM/PGD/HSJ/transfer/adaptive)"
	@echo "make render      - regenerate README + docs tables from results/*.json"
	@echo "make test        - pytest"
	@echo "make lint        - ruff check"
	@echo "make serve       - run the scoring API on 127.0.0.1:8000"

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

test: venv
	$(PY) -m pytest

lint: venv
	$(VENV_BIN)/ruff check ghostwire scripts tests

fmt: venv
	$(VENV_BIN)/ruff check --fix ghostwire scripts tests

serve: venv
	$(PY) -m uvicorn ghostwire.api.main:app --host 127.0.0.1 --port 8000

# Fast CI path: synthetic fixture only. Never writes to results/.
ci-synthetic: venv
	$(PY) -m pytest -m synthetic
	$(PY) scripts/train.py --config $(CONFIG)/models.yaml --synthetic --tag ci_synthetic

clean:
	rm -rf .pytest_cache .ruff_cache
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
