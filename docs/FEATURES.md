# Features

Twenty engineered features, all built by `ghostwire/features/pipeline.py`. The
registry in `ghostwire/features/registry.py` is the source of truth; a test fails
if this document and the registry drift apart.

## Causality

Every history feature for a transaction at `step = s` uses only rows of the same
account with `step < s`. Rows at the *same* step never see each other, so a batch
of transactions arriving in one hour cannot leak into one another. Two tests
enforce this:

* truncating every row after `s` leaves the row's feature vector unchanged;
* editing a later transaction's amount leaves earlier rows unchanged.

`ghostwire/features/differentiable.py` reimplements the row-local half in torch so
attacks can differentiate through it; a parity test asserts it reproduces the
pandas pipeline to `1e-4`.

## Mutable vs immutable

**Mutable** means a single-transaction attacker can move the feature at scoring
time, subject to the bounds in `configs/threat_model.yaml`. **Immutable** features
come from account history or identity and cannot be changed by one transaction.

### Row-local

| Feature | Kind | Mutable | Source | Description |
| --- | --- | --- | --- | --- |
| `log_amount` | derived | yes | `amount` | `log1p(amount)`; bounded to a ×[0.25, 4] multiplier |
| `type_CASH_IN` | raw | yes | `type` | one-hot |
| `type_CASH_OUT` | raw | yes | `type` | one-hot; fraud-capable |
| `type_DEBIT` | raw | yes | `type` | one-hot |
| `type_PAYMENT` | raw | yes | `type` | one-hot |
| `type_TRANSFER` | raw | yes | `type` | one-hot; fraud-capable |
| `error_orig` | derived | yes | `oldbalanceOrg, amount, newbalanceOrig` | `old - amount - new`; non-zero means the books do not reconcile |
| `error_dest` | derived | yes | `oldbalanceDest, amount, newbalanceDest` | `old + amount - new` on the receiving side |
| `amount_to_orig_balance` | derived | yes | `amount, oldbalanceOrg` | `amount / (oldbalanceOrg + 1)`; account-drain signal |
| `log_orig_balance` | derived | yes | `oldbalanceOrg` | `log1p` of the claimed originator balance |
| `log_dest_balance` | derived | yes | `oldbalanceDest` | `log1p` of the claimed destination balance |
| `hour_sin` | derived | yes | `step` | `sin(2π·step/24)` — cyclical hour |
| `hour_cos` | derived | yes | `step` | `cos(2π·step/24)` — cyclical hour |

### History (causal, per account)

| Feature | Kind | Mutable | Source | Description |
| --- | --- | --- | --- | --- |
| `log_gap` | history | yes (via `step`) | `step`, history | `log1p(hours since this account's previous transaction)`, 0 for a new account |
| `is_new_account` | history | no | history | 1 when the account has no earlier transaction |
| `prior_count` | history | no | history | lifetime count of the account's earlier transactions |
| `log_prior_amount_sum` | history | no | history | `log1p(sum of earlier amounts)` |
| `log_prior_amount_mean` | history | no | history | `log1p(mean of earlier amounts)` |
| `prior_count_24h` | history | yes (via `step`) | history, `step` | transactions in the 24 hours before this one |
| `log_prior_amount_24h` | history | yes (via `step`) | history, `step` | `log1p(amount sent in the previous 24 hours)` |

## Why only these

Deliberately excluded:

* `nameOrig` / `nameDest` — identifiers. Card/account identity is not a transferable
  behavioural signal, and using it would make the model memorise the simulator.
* `isFlaggedFraud` — label leakage.
* Aggregates over *future* rows, per-account normalisation over the whole dataset —
  leakage. Every quantity above is computed from the past only.
* Destination-side history. Adding it is reasonable, but it doubles the history
  store for a small gain and is left for a later phase.

## Recomputation under attack

The attacker perturbs **raw** fields only. After every perturbation the record is
repaired so that `newbalanceOrig = oldbalanceOrg - amount` and
`newbalanceDest = oldbalanceDest + amount`, then all derived features are rebuilt
from the repaired record and the (re-queried) account history. There is no code
path in which an attacker sets `error_orig` or `prior_count_24h` directly; the
attack space is 5 raw coordinates (`ghostwire/attacks/space.py`).

Consequence worth stating plainly: a successful attack forces `error_orig` and
`error_dest` to zero. PaySim fraud rows frequently leave a bookkeeping gap, so
"make the books balance" is itself a measurable evasion trick — the `repair_only`
row in the results quantifies exactly that, separately from the optimised attacks.
