"""Canonical schema for the PaySim transaction stream.

PaySim (ealaxi/paysim1) simulates mobile-money transactions. Columns:

===============  ==========================================================
step             1 unit == 1 hour of simulated time (1..743)
type             CASH_IN | CASH_OUT | DEBIT | PAYMENT | TRANSFER
amount           transaction amount
nameOrig         originating account id
oldbalanceOrg    originator balance before the transaction
newbalanceOrig   originator balance after the transaction
nameDest         destination account id
oldbalanceDest   destination balance before the transaction
newbalanceDest   destination balance after the transaction
isFraud          ground-truth label (1 == fraud)
isFlaggedFraud   legacy rule flag -- LEAKAGE, never used
===============  ==========================================================

``isFlaggedFraud`` is a hand-written rule (amount > 200k on TRANSFER) that would
leak the label, so it is dropped at load time and asserted absent downstream.
``nameOrig``/``nameDest`` are identifiers, never features: they are used only to
group transactions for causal account-history features.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

RAW_COLUMNS: tuple[str, ...] = (
    "step",
    "type",
    "amount",
    "nameOrig",
    "oldbalanceOrg",
    "newbalanceOrig",
    "nameDest",
    "oldbalanceDest",
    "newbalanceDest",
    "isFraud",
    "isFlaggedFraud",
)

NUMERIC_RAW: tuple[str, ...] = (
    "step",
    "amount",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
)

LABEL_COLUMN = "isFraud"
LEAKY_COLUMNS: tuple[str, ...] = ("isFlaggedFraud",)
ID_COLUMNS: tuple[str, ...] = ("nameOrig", "nameDest")

TXN_TYPES: tuple[str, ...] = ("CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER")
# PaySim only carries fraud on these two types; used by the threat model, never
# by the detector (the detector simply sees the type one-hot).
FRAUD_TYPES: tuple[str, ...] = ("CASH_OUT", "TRANSFER")

RAW_DTYPES: dict[str, str] = {
    "step": "int32",
    "type": "category",
    "amount": "float64",
    "nameOrig": "string",
    "oldbalanceOrg": "float64",
    "newbalanceOrig": "float64",
    "nameDest": "string",
    "oldbalanceDest": "float64",
    "newbalanceDest": "float64",
    "isFraud": "int8",
    "isFlaggedFraud": "int8",
}


@dataclass(frozen=True)
class Split:
    """A time-contiguous slice of the stream with its step bounds."""

    name: str
    frame: pd.DataFrame
    step_min: int
    step_max: int

    @property
    def n_rows(self) -> int:
        return int(len(self.frame))

    @property
    def n_fraud(self) -> int:
        return int(self.frame[LABEL_COLUMN].sum())

    @property
    def fraud_rate(self) -> float:
        return float(self.frame[LABEL_COLUMN].mean()) if len(self.frame) else 0.0


class SchemaError(ValueError):
    """Raised when a frame does not match the PaySim schema."""


def validate_raw_frame(frame: pd.DataFrame, *, require_label: bool = True) -> None:
    """Assert that ``frame`` carries the expected PaySim columns and dtypes."""
    required = set(RAW_COLUMNS) if require_label else set(RAW_COLUMNS) - {LABEL_COLUMN}
    missing = required - set(frame.columns)
    if missing:
        raise SchemaError(f"missing PaySim columns: {sorted(missing)}")
    unknown_types = set(frame["type"].astype(str).unique()) - set(TXN_TYPES)
    if unknown_types:
        raise SchemaError(f"unexpected transaction types: {sorted(unknown_types)}")
    if (frame["amount"] < 0).any():
        raise SchemaError("negative transaction amounts are not supported")
    if require_label and not frame[LABEL_COLUMN].isin([0, 1]).all():
        raise SchemaError(f"{LABEL_COLUMN} must be binary")


def drop_leaky_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """Drop columns that encode the label and must never reach a feature."""
    present = [c for c in LEAKY_COLUMNS if c in frame.columns]
    return frame.drop(columns=present)
