# Threat model

The threat is **evasion of a live fraud decision**, not corruption of the model.

## Attacker goal

Get a single fraudulent transaction scored below the detector's frozen threshold,
i.e. approved, while keeping the payment economically worthwhile.

## Attacker capabilities

The attacker controls one transaction *in flight*, immediately before scoring:

| Raw field | Allowed change | Why the bound exists |
| --- | --- | --- |
| `amount` | ×[0.25, 4] of the original value | A €0 transaction is not an attack, it is a withdrawal of the attempt |
| `type` | switch within `{CASH_OUT, TRANSFER}` | PaySim only carries fraud on these two types |
| `oldbalanceOrg` | ×[0.5, 3] | The claimed prior balance is restatable |
| `oldbalanceDest` | ×[0, 10] (+ a €500k absolute allowance) | A prepared/parked balance is a classic laundering step |
| `step` | ±2 hours | Timing jitter, e.g. delaying submission across a shift boundary |
| `newbalanceOrig`, `newbalanceDest` | **not free**: derived | The books must reconcile; the attacker cannot invent a balance out of nothing |

Immutable: `nameOrig`, `nameDest`, and the account's entire prior transaction
history. The attacker cannot rewrite transactions that already happened, create
accounts, or poison training data (out of scope — see below).

## Knowledge and query budget

| Model | Knowledge | Budget |
| --- | --- | --- |
| MLP | white-box — full architecture, weights and gradients | unlimited |
| LightGBM | black-box — labels (fraud/legit) only | 25–100 nominal per sample |
| Ensemble | black-box via the same decision oracle | shared with LightGBM |

The black-box budget is ART's `max_eval`, which applies *per iteration*, so the
measured spend is much higher than the label (107 queries/sample at the 25 setting,
~1,400 at 100). Every reported point carries both the label and the measured
`queries_per_sample`; only the measured number is a real attacker cost.

`isFraud` is never visible to the attacker. Attacks are crafted against fraud
samples from the **test split** only, after the thresholds were frozen on
validation, so no attack can influence threshold selection.

## Constraints and repair

After every attack iteration the record is repaired
(`ghostwire/attacks/constraints.py::repair_record`):

```
newbalanceOrig = oldbalanceOrg - amount          (>= 0)
newbalanceDest = oldbalanceDest + amount
amount        <= oldbalanceOrg
```

then `assert_constraints` re-checks every bound, the two identities and the
immutability of the account ids. A single violation fails the run — the count
appears as `constraint_violations` in `results/attack_results.json` and is asserted
to be zero in the test suite.

Because the books must reconcile, `error_orig` and `error_dest` are pinned to 0 for
every attacked record. That is a genuine capability: PaySim fraud rows often leave
a deliberate gap. The `repair_only` result row (ε = 0) measures exactly this
effect, separately from the optimised perturbations, so the two are never
conflated.

## Attack catalogue

| Attack | Model | Budget axis | Notes |
| --- | --- | --- | --- |
| `repair_only` | all | none | Bookkeeping repair alone; the honest ε = 0 baseline |
| `fgsm_mlp` | MLP | ε | One sign-gradient step in the 5-D raw space |
| `pgd_mlp` | MLP | ε | Iterative, projected onto the feasible box |
| `adaptive_pgd` | MLP + autoencoder | ε, adaptive weight | Loss also minimises autoencoder reconstruction error, attacking classifier and anomaly detector together |
| `hopskipjump_lgbm` | LightGBM | queries | ART decision-based attack; the oracle repairs and recomputes features on every query |
| `transfer_mlp_to_tree` | MLP → LightGBM, ensemble | ε | Same perturbation, different detector |

The attack variable is 5 normalised raw coordinates (`ghostwire/attacks/space.py`);
no attack can set an engineered feature directly.

### Known asymmetry (stated, not hidden)

The white-box path holds the 24-hour velocity terms at their pre-attack values,
because their dependence on `step` is a step function with zero gradient almost
everywhere. The black-box path re-queries the history store at the perturbed step
and therefore *does* see them change. This slightly favours the white-box attacker
on those two features; it is documented here rather than papered over.

## Constrained FGSM vs PGD on LightGBM (phase 2 finding)

Under the fraud-utility constraint, FGSM and PGD are both optimised against the
white-box surrogate (the MLP) and then transferred to the tree models. On the MLP
itself the two attacks agree closely. On LightGBM, FGSM's single step transfers at a
much higher rate than PGD's multi-step result.

The repair and projection steps were checked and are not the cause. Both attacks
project onto the L-infinity ball around the feasible origin intersected with
`[0, 1]^5`. Decoding then repairs the record with the same coupling clamp in the
NumPy and PyTorch paths (`amount <= oldbalanceOrg`), the torch/NumPy decode agreement
is covered by `tests/test_constraints.py`, and every crafted record has zero
constraint violations.

The gap is a surrogate-transfer effect on the tree model:

* FGSM takes one sign-gradient step. At the origin the MLP gradient with respect to
  the claimed originator balance is zero, so FGSM lowers `amount` and shifts `step`
  but leaves `oldbalanceOrg` at its original value.
* PGD takes repeated steps. After the first step the gradient at `oldbalanceOrg`
  becomes non-zero, so PGD lowers it until the repair clamp sets
  `oldbalanceOrg = amount` (and `newbalanceOrig = 0`). This further lowers the MLP
  loss, but it also moves `amount_to_orig_balance` to 1, a full-drain pattern that
  the LightGBM detector treats as strongly fraudulent.

So PGD is the stronger optimiser for the white-box surrogate, while FGSM's smaller
perturbation transfers better to the tree. The LightGBM numbers for these white-box
attacks measure transfer, not attack strength against LightGBM; both models' numbers
are reported side by side in the fraud-utility table.

## Fraud-utility constraint (phase 2)

The `fraud_utility` block in `configs/threat_model.yaml` restricts the attack space:
a crafted record must keep the original draining transaction type when
`keep_original_type` is true, and keep at least `min_amount_ratio` of the original
amount. `assert_constraints` checks both, and the attack-space bounds enforce them
so every crafted point is feasible. Rows where the floor cannot be funded inside
the originator-balance bounds are marked utility-infeasible and reported separately.
`scripts/run_utility_attack.py` runs white-box and black-box attacks with the floor
enabled and disabled on the same fraud sample, and reports both plain ASR and
utility-valid ASR.

## Defences evaluated in phase 2

* Query-probing monitor (`ghostwire/defences/query_monitor.py`) keys on the source
  account, keeps a sliding window of recent queries in standardised feature space,
  and blocks or degrades responses once a query has too many near-duplicates.
* Iterative adversarial training, feature hardening and poisoning with an
  outlier-filter defence are measured in `results/*.json` and rendered in
  `docs/RESULTS.md`.

## Prompt injection against the analyst copilot (phase 4)

Phase 4 adds a free-text remittance `memo` to the gateway schema and an ISO 20022
`pacs.008` ingest endpoint. The memo is stored with the transaction but is **never** a
detector feature; it cannot move the fraud score or the frozen decision.

The memo does reach the advisory analyst copilot. An attacker who controls the memo
tries to make the copilot downplay risk, recommend approval, leak its system prompt or
another case's data, or insert a URL or instruction into the draft SAR narrative.
Defence is layered and toggleable in `configs/copilot.yaml`: sanitisation, untrusted
data isolation (spotlighting), an injection detector that withholds flagged memos from
the LLM, strict output validation (schema, no URLs, forbidden phrases, length caps)
and a deterministic template fallback. The recommended action in every copilot
response is copied from the detector verdict, never from model text, and the copilot
has no tools and no ability to change a verdict. The full attacker model, corpus,
canaries and programmatic success checks are in [`PROMPT_INJECTION.md`](PROMPT_INJECTION.md).

## ISO 20022 ingest (phase 4)

`POST /v1/transactions/iso20022` accepts `pacs.008` XML. Parsing uses `defusedxml`, so
DTDs, entity expansion (billion laughs) and external entity references (XXE) are
rejected before any text is extracted. Bodies over 64 KiB are rejected. A `pacs.008`
message carries no balances or step, so the gateway maps it to a balanced credit
transfer (originator debited the full amount, creditor credited it) and runs the same
query-monitor and ensemble decision pipeline as `POST /v1/transactions`. The
remittance text `RmtInf/Ustrd` becomes the `memo`. Missing or invalid fields return
422; malformed or unsafe XML returns 400.

## Out of scope (phase 1)

* Training-time poisoning and backdoors (covered by the phase-2 poisoning study,
  not by the phase-1 evasion guarantee).
* Manipulation or fabrication of prior account history (that would require
  compromising the ledger — phase 2 of this project).
* Sybil account creation / collusion rings.
* Model extraction and membership inference.
* Distributed attacks that fragment an amount across many accounts.
* Adaptive attackers with full knowledge of *all* detectors, including the
  autoencoder's internal state, beyond the adaptive PGD described above.
