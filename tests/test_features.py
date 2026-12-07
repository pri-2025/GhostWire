"""Feature causality, parity with the attack path, and registry consistency."""

from __future__ import annotations

import numpy as np
import pytest

from ghostwire.features.pipeline import build_features, recompute_features
from ghostwire.features.registry import FEATURE_ORDER, FEATURE_SPECS, N_FEATURES


def test_registry_matches_feature_order() -> None:
    assert set(FEATURE_ORDER) == set(FEATURE_SPECS)
    assert len(FEATURE_ORDER) == N_FEATURES
    for name, spec in FEATURE_SPECS.items():
        assert spec.name == name
        assert spec.kind in {"raw", "derived", "history"}
        assert spec.description


def test_no_future_leakage_when_truncating(prepared, data_cfg) -> None:
    """A row's features must not change when later rows are removed."""
    full = build_features(prepared.raw, window=int(data_cfg["features"]["velocity_window_steps"]))
    account_counts = prepared.raw.groupby("nameOrig").size()
    busy_account = account_counts.idxmax()
    rows = prepared.raw.loc[prepared.raw["nameOrig"] == busy_account]
    middle = rows.iloc[len(rows) // 2]
    cut = int(middle["step"])

    truncated = prepared.raw.loc[prepared.raw["step"] <= cut].reset_index(drop=True)
    partial = build_features(truncated, window=int(data_cfg["features"]["velocity_window_steps"]))

    txn_id = int(middle["txn_id"])
    assert txn_id in partial.features.index
    np.testing.assert_allclose(
        full.features.loc[txn_id, list(FEATURE_ORDER)].to_numpy(dtype=float),
        partial.features.loc[txn_id, list(FEATURE_ORDER)].to_numpy(dtype=float),
        rtol=0,
        atol=1e-6,
    )


def test_no_leakage_from_modified_future_transaction(prepared, data_cfg) -> None:
    """Editing a later transaction must not move an earlier transaction's features."""
    window = int(data_cfg["features"]["velocity_window_steps"])
    account_counts = prepared.raw.groupby("nameOrig").size()
    busy_account = account_counts.idxmax()
    rows = prepared.raw.loc[prepared.raw["nameOrig"] == busy_account]
    target = rows.iloc[0]
    later = rows.iloc[-1]

    mutated = prepared.raw.copy()
    mutated.loc[mutated["txn_id"] == int(later["txn_id"]), "amount"] = 9_999_999.0

    before = build_features(prepared.raw, window=window).features
    after = build_features(mutated, window=window).features
    np.testing.assert_allclose(
        before.loc[int(target["txn_id"]), list(FEATURE_ORDER)].to_numpy(dtype=float),
        after.loc[int(target["txn_id"]), list(FEATURE_ORDER)].to_numpy(dtype=float),
        rtol=0,
        atol=1e-6,
    )


def test_same_step_transactions_are_not_history(data_cfg) -> None:
    """Ties at the same step must not count as prior history."""
    import pandas as pd

    frame = pd.DataFrame(
        {
            "step": [5, 5, 6],
            "type": ["CASH_OUT", "CASH_OUT", "CASH_OUT"],
            "amount": [100.0, 200.0, 50.0],
            "nameOrig": ["A", "A", "A"],
            "oldbalanceOrg": [1000.0, 1000.0, 700.0],
            "newbalanceOrig": [900.0, 800.0, 650.0],
            "nameDest": ["M1", "M1", "M1"],
            "oldbalanceDest": [0.0, 0.0, 300.0],
            "newbalanceDest": [100.0, 300.0, 350.0],
            "isFraud": [0, 0, 0],
            "txn_id": [0, 1, 2],
        }
    )
    built = build_features(frame, window=int(data_cfg["features"]["velocity_window_steps"]))
    features = built.features
    assert features.loc[0, "prior_count"] == 0
    assert features.loc[1, "prior_count"] == 0  # same step as row 0
    assert features.loc[2, "prior_count"] == 2
    assert features.loc[2, "is_new_account"] == 0
    assert features.loc[0, "is_new_account"] == 1
    assert np.isclose(features.loc[2, "log_prior_amount_sum"], np.log1p(300.0))


def test_recompute_matches_training_features(prepared, rng, data_cfg) -> None:
    """The attack-side recomputation must reproduce the stored feature vector."""
    window = int(data_cfg["features"]["velocity_window_steps"])
    raw = prepared.raw
    sample = rng.choice(len(raw), size=200, replace=False)
    worst = 0.0
    for index in sample:
        row = raw.iloc[int(index)]
        record = row.to_dict()
        constants = prepared.history.constants(record["nameOrig"], int(record["step"]))
        rebuilt = recompute_features(record, constants, window=window)
        stored = prepared.features.loc[int(row["txn_id"])]
        for name in FEATURE_ORDER:
            worst = max(worst, abs(rebuilt[name] - float(stored[name])))
    assert worst < 1e-4, f"max feature mismatch {worst:.6f}"


def test_feature_matrix_is_finite(prepared) -> None:
    X = prepared.X("test")
    assert np.isfinite(X).all()
    assert X.dtype == np.float32
    assert X.shape[1] == N_FEATURES


def test_splits_are_time_ordered(prepared) -> None:
    train, val, test = (
        prepared.splits[name] for name in ("train", "val", "test")
    )
    assert train.step_max < val.step_min
    assert val.step_max < test.step_min
    assert train.n_fraud > 0 and test.n_fraud > 0


def test_docs_document_every_feature() -> None:
    """docs/FEATURES.md must mention every engineered feature."""
    from tests.conftest import project_root

    text = (project_root() / "docs" / "FEATURES.md").read_text(encoding="utf-8")
    missing = [name for name in FEATURE_ORDER if name not in text]
    assert not missing, f"undocumented features: {missing}"


@pytest.mark.parametrize("name", FEATURE_ORDER)
def test_feature_specs_have_threat_metadata(name: str) -> None:
    spec = FEATURE_SPECS[name]
    assert isinstance(spec.mutable, bool)
    assert spec.source
