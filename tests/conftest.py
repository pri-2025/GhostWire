"""Shared fixtures: a small synthetic stream and a tiny trained model store.

Everything here is CI-only. The synthetic generator is never used for reported
numbers, and every artifact is written into a temporary directory.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from ghostwire.config import load_config
from ghostwire.data.prepare import PreparedData, prepare_data
from ghostwire.data.synthetic import make_synthetic_paysim
from ghostwire.eval.harness import run_baseline
from ghostwire.models import (
    AutoencoderDetector,
    EnsembleDetector,
    IsolationForestDetector,
    LGBMDetector,
    MLPDetector,
)
from ghostwire.models.store import save_detector
from ghostwire.seeding import set_global_seed

TINY_MODELS: dict[str, Any] = {
    "seed": 1337,
    "lgbm": {
        "n_estimators": 40,
        "learning_rate": 0.1,
        "num_leaves": 15,
        "min_child_samples": 20,
        "n_jobs": 2,
        "deterministic": True,
        "force_col_wise": True,
    },
    "mlp": {
        "hidden_dims": [16, 8],
        "dropout": 0.1,
        "lr": 0.005,
        "batch_size": 512,
        "epochs": 2,
        "focal_gamma": 2.0,
        "focal_alpha": 0.75,
    },
    "autoencoder": {"hidden_dims": [12, 6], "latent_dim": 6, "epochs": 2, "batch_size": 256},
    "isolation_forest": {"n_estimators": 20, "max_samples": 0.5, "contamination": "auto"},
    "ensemble": {
        "weights": {"lgbm": 0.55, "mlp": 0.15, "autoencoder": 0.2, "isolation_forest": 0.1}
    },
}


@pytest.fixture(scope="session")
def synthetic_frame():
    """Small, deterministic, PaySim-shaped frame for the whole test session."""
    return make_synthetic_paysim(n_rows=6_000, n_accounts=700, n_steps=120, seed=7)


@pytest.fixture(scope="session")
def data_cfg() -> dict[str, Any]:
    """Real data config (split fractions are what we test)."""
    return load_config("configs/data.yaml")


@pytest.fixture(scope="session")
def prepared(tmp_path_factory, synthetic_frame, data_cfg) -> PreparedData:
    """Features for the synthetic stream, cached in a temp directory."""
    cache = tmp_path_factory.mktemp("features")
    return prepare_data(
        data_cfg, frame=synthetic_frame, use_cache=False, label="test", cache_dir=cache
    )


@pytest.fixture(scope="session")
def tiny_store(tmp_path_factory, prepared, data_cfg):
    """Train tiny detectors once and freeze thresholds. Returns (models_dir, results_dir)."""
    set_global_seed(1337)
    base = tmp_path_factory.mktemp("store")
    models_dir = base / "models"
    results_dir = base / "results"
    models_dir.mkdir()
    results_dir.mkdir()

    X_train, y_train = prepared.X("train"), prepared.y("train")

    detectors: dict[str, Any] = {
        "lgbm": LGBMDetector(TINY_MODELS["lgbm"], seed=1337).fit(X_train, y_train),
        "mlp": MLPDetector(TINY_MODELS["mlp"], seed=1337).fit(X_train, y_train),
        "autoencoder": AutoencoderDetector(TINY_MODELS["autoencoder"], seed=1337).fit(
            X_train, y_train
        ),
        "isolation_forest": IsolationForestDetector(
            TINY_MODELS["isolation_forest"], seed=1337
        ).fit(X_train, y_train),
    }
    for name, detector in detectors.items():
        save_detector(
            detector,
            name,
            config=TINY_MODELS[name],
            data={"synthetic": True},
            metrics={},
            models_dir=models_dir,
        )

    ensemble = EnsembleDetector(
        detectors, TINY_MODELS["ensemble"]["weights"], seed=1337
    ).fit(X_train, y_train)
    save_detector(
        ensemble,
        "ensemble",
        config=TINY_MODELS["ensemble"],
        data={"synthetic": True},
        metrics={},
        models_dir=models_dir,
    )

    eval_cfg = copy.deepcopy(load_config("configs/eval.yaml"))
    eval_cfg["metrics"]["fpr_points"] = [0.01, 0.001]
    run_baseline(
        prepared,
        {**detectors, "ensemble": ensemble},
        eval_cfg,
        results_dir=results_dir,
        models_dir=models_dir,
        dataset_name="synthetic-ci-fixture",
        extra={"synthetic": True, "seed": 1337},
    )
    return models_dir, results_dir


@pytest.fixture(scope="session")
def fraud_rows(prepared, data_cfg):
    """A handful of raw test-split fraud rows with their txn_ids."""
    fraud = prepared.raw_split("test")
    fraud = fraud.loc[fraud["isFraud"] == 1].sort_values("txn_id").head(24)
    assert not fraud.empty
    return fraud


@pytest.fixture(scope="session")
def rng() -> np.random.Generator:
    """Seeded RNG for property-style tests."""
    return np.random.default_rng(2024)


def project_root() -> Path:
    """Repository root."""
    return Path(__file__).resolve().parents[1]
