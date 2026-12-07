"""Single source of truth for the engineered feature set.

Every feature the detectors consume is declared here with:

* ``kind``      -- ``raw`` (row-local), ``derived`` (computed from raw fields) or
                   ``history`` (computed from the account's earlier transactions),
* ``mutable``   -- can a single-transaction attacker change it at scoring time?
* ``source``    -- which raw fields it comes from,
* ``description``.

``tests/test_features.py`` asserts that :data:`FEATURE_ORDER` and
:data:`FEATURE_SPECS` stay in sync, so docs/FEATURES.md cannot drift from code.
"""

from __future__ import annotations

from dataclasses import dataclass

from ghostwire.data.schema import TXN_TYPES


@dataclass(frozen=True)
class FeatureSpec:
    """Documentation + threat-model metadata for one engineered feature."""

    name: str
    kind: str
    mutable: bool
    source: str
    description: str


FEATURE_ORDER: tuple[str, ...] = (
    "log_amount",
    "type_CASH_IN",
    "type_CASH_OUT",
    "type_DEBIT",
    "type_PAYMENT",
    "type_TRANSFER",
    "error_orig",
    "error_dest",
    "amount_to_orig_balance",
    "log_orig_balance",
    "log_dest_balance",
    "hour_sin",
    "hour_cos",
    "log_gap",
    "is_new_account",
    "prior_count",
    "log_prior_amount_sum",
    "log_prior_amount_mean",
    "prior_count_24h",
    "log_prior_amount_24h",
)

FEATURE_SPECS: dict[str, FeatureSpec] = {
    "log_amount": FeatureSpec(
        "log_amount",
        "derived",
        True,
        "amount",
        "log1p(amount). Bounded by the threat model to a x[0.25, 4] multiplier.",
    ),
    **{
        f"type_{txn_type}": FeatureSpec(
            f"type_{txn_type}",
            "raw",
            True,
            "type",
            f"One-hot indicator for {txn_type}.",
        )
        for txn_type in TXN_TYPES
    },
    "error_orig": FeatureSpec(
        "error_orig",
        "derived",
        True,
        "oldbalanceOrg, amount, newbalanceOrig",
        "oldbalanceOrg - amount - newbalanceOrig. Non-zero means the originator's "
        "books do not reconcile; the attacker must drive it to 0 to look legitimate.",
    ),
    "error_dest": FeatureSpec(
        "error_dest",
        "derived",
        True,
        "oldbalanceDest, amount, newbalanceDest",
        "oldbalanceDest + amount - newbalanceDest. Same reconciliation signal on the "
        "receiving side.",
    ),
    "amount_to_orig_balance": FeatureSpec(
        "amount_to_orig_balance",
        "derived",
        True,
        "amount, oldbalanceOrg",
        "amount / (oldbalanceOrg + 1). Large values mean the account is being drained.",
    ),
    "log_orig_balance": FeatureSpec(
        "log_orig_balance",
        "derived",
        True,
        "oldbalanceOrg",
        "log1p(claimed originator balance before the transaction).",
    ),
    "log_dest_balance": FeatureSpec(
        "log_dest_balance",
        "derived",
        True,
        "oldbalanceDest",
        "log1p(claimed destination balance before the transaction).",
    ),
    "hour_sin": FeatureSpec(
        "hour_sin", "derived", True, "step", "sin(2*pi*step/24): cyclical hour of day."
    ),
    "hour_cos": FeatureSpec(
        "hour_cos", "derived", True, "step", "cos(2*pi*step/24): cyclical hour of day."
    ),
    "log_gap": FeatureSpec(
        "log_gap",
        "history",
        True,
        "step, account history",
        "log1p(hours since this account's previous transaction); 0 for new accounts. "
        "Changes if the attacker shifts `step`.",
    ),
    "is_new_account": FeatureSpec(
        "is_new_account",
        "history",
        False,
        "account history",
        "1 when the account has no earlier transaction in the stream.",
    ),
    "prior_count": FeatureSpec(
        "prior_count",
        "history",
        False,
        "account history",
        "Lifetime count of the originator's earlier transactions (strictly earlier step).",
    ),
    "log_prior_amount_sum": FeatureSpec(
        "log_prior_amount_sum",
        "history",
        False,
        "account history",
        "log1p(sum of the originator's earlier transaction amounts).",
    ),
    "log_prior_amount_mean": FeatureSpec(
        "log_prior_amount_mean",
        "history",
        False,
        "account history",
        "log1p(mean of the originator's earlier transaction amounts).",
    ),
    "prior_count_24h": FeatureSpec(
        "prior_count_24h",
        "history",
        True,
        "account history, step",
        "Originator transactions in the 24 hours before this one.",
    ),
    "log_prior_amount_24h": FeatureSpec(
        "log_prior_amount_24h",
        "history",
        True,
        "account history, step",
        "log1p(amount sent by the originator in the 24 hours before this one).",
    ),
}

#: Features that an attacker can move under the threat model in configs/threat_model.yaml.
MUTABLE_FEATURES: tuple[str, ...] = tuple(
    name for name, spec in FEATURE_SPECS.items() if spec.mutable
)

#: Features the attacker cannot influence (identity / prior history).
IMMUTABLE_FEATURES: tuple[str, ...] = tuple(
    name for name, spec in FEATURE_SPECS.items() if not spec.mutable
)

N_FEATURES = len(FEATURE_ORDER)


def feature_index(name: str) -> int:
    """Position of ``name`` inside a feature vector."""
    return FEATURE_ORDER.index(name)
