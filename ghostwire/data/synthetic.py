"""Tiny synthetic PaySim-shaped generator.

**This exists only for unit tests and CI.** It produces a small, fast, fully
deterministic frame with the same schema and the same qualitative structure as
PaySim (one hour per ``step``, balance bookkeeping, fraud concentrated in
CASH_OUT/TRANSFER that empties the account). Numbers produced from it are never
reported in the README or docs; scripts refuse to write to ``results/`` when
``--synthetic`` is passed.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ghostwire.data.schema import RAW_COLUMNS, TXN_TYPES

SYNTHETIC_BANNER = "SYNTHETIC-CI-FIXTURE"


def make_synthetic_paysim(
    n_rows: int = 40_000,
    n_accounts: int = 3_000,
    n_merchants: int = 300,
    n_steps: int = 240,
    fraud_rate: float = 0.012,
    seed: int = 7,
) -> pd.DataFrame:
    """Generate a deterministic PaySim-like frame for tests.

    Guarantees that make it useful for the pipeline tests:

    * strictly increasing ``step`` values across the whole frame (time splits work),
    * several transactions per account (velocity features are exercised),
    * same-step ties for some accounts (causality edge case),
    * fraud rows whose balances are *inconsistent* (so the attack has signal to remove),
    * positive fraud labels confined to CASH_OUT / TRANSFER.
    """
    rng = np.random.default_rng(seed)
    steps = np.sort(rng.integers(1, n_steps + 1, size=n_rows))

    orig = np.array([f"C{idx:07d}" for idx in rng.integers(0, n_accounts, size=n_rows)])
    dest = np.where(
        rng.random(n_rows) < 0.55,
        np.array([f"M{idx:07d}" for idx in rng.integers(0, n_merchants, size=n_rows)]),
        np.array([f"C{idx:07d}" for idx in rng.integers(0, n_accounts, size=n_rows)]),
    )

    type_probs = np.array([0.22, 0.35, 0.03, 0.30, 0.10])
    types = rng.choice(np.array(TXN_TYPES), size=n_rows, p=type_probs)

    amount = np.round(np.exp(rng.normal(6.3, 1.15, size=n_rows)), 2)
    old_orig = np.round(amount * rng.uniform(0.2, 6.0, size=n_rows) + rng.uniform(0, 500, n_rows), 2)
    old_dest = np.round(np.exp(rng.normal(6.0, 1.1, size=n_rows)), 2)

    is_fraud = (rng.random(n_rows) < fraud_rate) & np.isin(types, ["CASH_OUT", "TRANSFER"])
    # Fraud drains the account and leaves a deliberate bookkeeping gap.
    amount = np.where(is_fraud, old_orig, amount)
    new_orig = np.where(is_fraud, 0.0, np.maximum(old_orig - amount, 0.0))
    new_dest = np.where(is_fraud, old_dest, old_dest + amount)

    frame = pd.DataFrame(
        {
            "step": steps.astype("int32"),
            "type": types,
            "amount": amount,
            "nameOrig": orig,
            "oldbalanceOrg": old_orig,
            "newbalanceOrig": np.round(new_orig, 2),
            "nameDest": dest,
            "oldbalanceDest": old_dest,
            "newbalanceDest": np.round(new_dest, 2),
            "isFraud": is_fraud.astype("int8"),
            # Deliberately near-useless rule flag, present to prove it is dropped.
            "isFlaggedFraud": ((amount > 200_000) & (types == "TRANSFER")).astype("int8"),
        }
    )
    frame = frame.loc[:, list(RAW_COLUMNS)]

    # Force a few same-step ties for the same account to exercise tie handling.
    tie_rows = min(20, n_rows - 2)
    for offset in range(0, tie_rows, 2):
        frame.loc[offset + 1, "step"] = frame.loc[offset, "step"]
        frame.loc[offset + 1, "nameOrig"] = frame.loc[offset, "nameOrig"]
    frame = frame.sort_values("step", kind="mergesort").reset_index(drop=True)
    return frame


def make_synthetic_raw_row(seed: int = 11) -> dict[str, float | str | int]:
    """One synthetic raw transaction, for API and constraint tests."""
    frame = make_synthetic_paysim(n_rows=50, n_accounts=20, n_steps=20, seed=seed)
    row = frame.iloc[0].to_dict()
    return row
