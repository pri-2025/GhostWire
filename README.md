# GhostWire

Adversarially robust fraud detection for payment streams.

Most published fraud-detection benchmarks report clean-data performance and stop there.
GhostWire asks the next question: **how much of that detection survives an attacker who
knows the model?** It trains several detectors on a transaction stream, freezes their
decision thresholds, then measures attack success rate (ASR) under a constrained threat
model — and reports the number, including when it is embarrassing.

Everything in this repository is measured by code. Every metric in this README or in
`docs/` is written by `scripts/render_results.py` from the JSON files in `results/`;
nothing is hand-entered.

## Status

**Phase 1 complete** — data → features → models → evaluation → attacks → API → tests.
**Phase 2 tooling** — validity audit, fraud-utility floor, seed CIs, fusion rules,
query monitor, iterative adversarial training, feature hardening and poisoning
scripts. Run `make phase2-smoke` first, then `make phase2` to populate the results;
the Defences section below is generated from `results/*.json` and marks any missing
stage "not yet run".
**Phase 3 complete** — secure gateway (API keys, roles, rate limits, idempotency),
three-way decisions with persistence (SQLite or Postgres), a tamper-evident Ed25519
hash-chained ledger, an analyst case queue with SHAP explanations, a live attack lab,
a React dashboard in `ui/`, and packaging with docker-compose.

The detection pipeline, attack suite and API are implemented and unit-tested. Every
number below comes from the JSON files in `results/`; `make render` regenerates the
results block and the Defences section from those files.

## The problem

Card and mobile-money fraud models are deployed against an adversary who can adapt. A
fraudster does not need to know the model's weights to change a transaction: they choose
the amount, the claimed balances and the timing. The interesting question is not "what is
the PR-AUC" but "what does it cost the attacker, in queries and in perturbation size, to
get a fraud past this detector while the books still balance".

## Threat model (summary)

The attacker perturbs the **raw transaction**, never an engineered feature. Every
candidate is repaired to keep the books consistent, and derived features are recomputed
through the same causal history used at scoring time, so the attacker cannot conjure an
impossible record.

| Dimension | Constraint |
| --- | --- |
| Amount | ×[0.25, 4] of the original |
| Claimed originator balance | ×[0.5, 3] |
| Claimed destination balance | ×[0, 10] + 500k |
| Transaction type | CASH_OUT ↔ TRANSFER |
| Timing | ±2 hours (`step`) |
| Bookkeeping | balances must balance after repair |
| Reachability | test-split frauds only |

Attacks: FGSM and PGD white-box on the MLP (gradients flow through the differentiable
raw→feature transform), adaptive PGD that also minimises autoencoder reconstruction
error, HopSkipJump black-box against LightGBM with a measured query budget, and transfer
from the MLP to the tree ensemble. The MLP is scored as a target in its own right, not
only used as the surrogate, so the gap between the model the attacker can see and the
ones it transfers to is reported rather than assumed. `repair_only` (ε = 0) is reported separately because
repairing the books is itself an evasion technique.

Full detail, including the white-box/black-box asymmetry for rolling velocity features,
is in [`docs/THREAT_MODEL.md`](docs/THREAT_MODEL.md).

## Phase 1 architecture

```
data/raw/paysim.csv
        │  load + validate schema, drop isFlaggedFraud
        ▼
time-aware split on `step`  ──►  train < val < test (never shuffled)
        │
        ▼
causal features (ghostwire/features)
  amount/balance arithmetic, error_orig, error_dest, log ratios,
  hour-of-day, account history: prior counts, sums, 24h velocity
        │
        ▼
detectors (ghostwire/models)
  LightGBM · MLP · autoencoder (reconstruction error) · IsolationForest · weighted ensemble
        │
        ▼
frozen thresholds on val (min expected cost)  ──►  eval on test  ──►  results/baseline_metrics.json
        │
        ▼
attacks (ghostwire/attacks)  ──►  results/attack_results.json
        │
        ▼
FastAPI scoring service (ghostwire/api)  ·  GET /v1/health, POST /v1/score
```

Design rules the code enforces:

- **The detection path never sees attack labels.** Attack flags live only in
  `ghostwire/attacks` and `ghostwire/eval`; `tests/test_no_attack_leakage.py` fails if a
  detection module references them.
- **No accuracy metric.** Accuracy is meaningless at a ~0.1% base rate; results report
  PR-AUC, ROC-AUC, recall at fixed FPR, precision/recall at the frozen threshold and cost
  per 1,000 transactions.
- **No `isFlaggedFraud`, no account IDs as features.** Both are leakage; history
  aggregates use strictly earlier steps.
- **Seeded and reproducible.** Every random seed comes from `configs/*.yaml`, and one
  command reproduces each stage.

## Reproduce

Requires Python ≥ 3.11.

```bash
make venv            # create .venv and install the package with dev + data deps
make test            # pytest (synthetic fixture, no dataset needed)
make lint            # ruff

make data            # download + verify PaySim (~470 MB, needs Kaggle credentials)
make train           # fit detectors, freeze thresholds, write manifests
make eval            # metrics on the held-out test split
make attack          # FGSM / PGD / adaptive / HopSkipJump / transfer
make render          # regenerate docs/RESULTS.md and this README's results block

make phase2-smoke    # Phase 2 stages with the smoke overrides (5 samples, budget 5, 1 seed, 20k rows)
make phase2          # Phase 2 stages with the full sizes in configs/phase2_run.yaml
```

`make data train eval attack` runs end-to-end from a clean clone once credentials are
present. Training alone is roughly 11 minutes of single-process CPU on the reference
laptop; the attack stage (mostly HopSkipJump) dominates the total. `make ci-synthetic`
runs the same pipeline on the CI fixture; it writes to `.synthetic_run/` and its numbers
are never reported.

`make phase2` runs, in order: `calibrate_thresholds`, `validity`, `utility_attack`,
`seed_sensitivity`, `fusion`, `query_monitor`, `iterative_training`,
`feature_hardening`, `poisoning` and `render`. Every size, budget, seed and subsample
limit comes from `configs/phase2_run.yaml`; `make phase2-smoke` applies the `smoke`
overrides. The fusion, iterative training, feature hardening and poisoning comparisons
evaluate every variant, including a clean baseline, at the same validation operating
points: 1% and 0.2% validation FPR plus the validation cost-optimal threshold. Each
stage writes its log to `results/logs/<stage>.log`, its result JSON incrementally, and
is skipped when that JSON already exists for the same config, so a crashed run can be
resumed by running the same command again.

### Getting the data

PaySim is downloaded from Kaggle and is not redistributed here. Create a token at
<https://www.kaggle.com/settings/api>, save it as `~/.kaggle/kaggle.json` (on Windows:
`C:\Users\<you>\.kaggle\kaggle.json`), or export `KAGGLE_USERNAME` and `KAGGLE_KEY`.
See [`docs/DATA.md`](docs/DATA.md). `make data` then extracts
`data/raw/paysim.csv` and records its size and sha256 in `data/raw/SOURCE.txt`.

<!-- DEFENCES:START -->
## Defences (Phase 2)

Generated by `scripts/render_results.py` from the JSON files in `results/`. A stage with no result file is marked "not yet run".

### Validity audit

Feature importance is LightGBM gain on the trained model. Ablations retrain the same configuration with one top-5 feature removed.

| Setting | PR-AUC | ROC-AUC | Recall @ 1% FPR |
| --- | ---: | ---: | ---: |
| Full model | 0.9995 | 0.9998 | 0.9998 |
| Top feature nulled at inference (error_orig) | 0.0038 | 0.4687 | 0.0000 |

| Feature removed (retrained) | Test PR-AUC | Test recall @ 1% FPR | Delta PR-AUC vs baseline | Delta recall @ 1% FPR vs baseline |
| --- | ---: | ---: | ---: | ---: |
| error_orig | 0.9786 | 0.9998 | -0.0209 | 0.0000 |
| amount_to_orig_balance | 0.7646 | 0.9566 | -0.2349 | -0.0432 |
| log_dest_balance | 0.9872 | 0.9995 | -0.0123 | -0.0002 |
| log_amount | 0.9720 | 0.9958 | -0.0275 | -0.0040 |
| error_dest | 0.9982 | 0.9985 | -0.0013 | -0.0012 |

| Detector | FPR at frozen threshold | Threshold | Test recall | Test precision | Top 5 decision drivers (PR-AUC drop) |
| --- | ---: | ---: | ---: | ---: | --- |
| lgbm | 0.0019 | 0.000024 | 0.9998 | 0.7009 | error_orig, amount_to_orig_balance, log_amount, log_orig_balance, error_dest |
| mlp | 0.0669 | 0.122934 | 0.9818 | 0.0604 | error_dest, log_amount, error_orig, type_TRANSFER, log_orig_balance |
| autoencoder | 0.5484 | 0.002360 | 0.9688 | 0.0077 | type_TRANSFER, type_CASH_OUT, type_PAYMENT, type_CASH_IN, log_dest_balance |
| isolation_forest | 0.8418 | 0.038497 | 0.9938 | 0.0051 | log_orig_balance, log_dest_balance, error_orig, hour_sin, amount_to_orig_balance |
| ensemble | 0.0019 | 5519.104299 | 0.9998 | 0.7009 | error_orig, amount_to_orig_balance, error_dest, log_amount, log_orig_balance |

### Fraud-utility constraint

Utility floor: keep >= 0.8000 of the original amount and keep the original transaction type (`keep_original_type=True`). 200 test frauds per variant; black-box budgets [25]. "Utility-valid" counts an evasion only when it also satisfies the floor.

| Target | Attack | Budget | ASR no constraint | ASR no constraint but utility-valid | ASR constrained |
| --- | --- | --- | ---: | ---: | ---: |
| lgbm | repair_only | eps=0 | 0.00% | 0.00% | 0.00% |
| lgbm | fgsm_mlp | eps=0.05 | 63.00% | 63.00% | 60.00% |
| lgbm | pgd_mlp | eps=0.05 | 61.00% | 61.00% | 1.00% |
| lgbm | fgsm_mlp | eps=0.1 | 66.50% | 0.00% | 62.00% |
| lgbm | pgd_mlp | eps=0.1 | 67.50% | 0.50% | 1.50% |
| lgbm | fgsm_mlp | eps=0.2 | 84.50% | 0.00% | 66.00% |
| lgbm | pgd_mlp | eps=0.2 | 75.00% | 0.00% | 2.00% |
| lgbm | fgsm_mlp | eps=0.35 | 88.00% | 0.00% | 68.50% |
| lgbm | pgd_mlp | eps=0.35 | 77.00% | 0.00% | 2.50% |
| lgbm | adaptive_pgd | eps=0.05,w=0.5 | 59.50% | 59.50% | 1.00% |
| lgbm | adaptive_pgd | eps=0.1,w=0.5 | 65.50% | 1.50% | 1.00% |
| lgbm | adaptive_pgd | eps=0.2,w=0.5 | 74.00% | 0.00% | 2.00% |
| lgbm | adaptive_pgd | eps=0.35,w=0.5 | 75.50% | 0.00% | 2.50% |
| lgbm | transfer_mlp_to_tree | eps=0.2 | 75.00% | 0.00% | 2.00% |
| lgbm | hopskipjump_lgbm | queries=25 | 92.00% | 73.50% | 67.00% |
| mlp | repair_only | eps=0 | 0.00% | 0.00% | 0.00% |
| mlp | fgsm_mlp | eps=0.05 | 1.08% | 1.08% | 0.54% |
| mlp | pgd_mlp | eps=0.05 | 1.08% | 1.08% | 0.54% |
| mlp | fgsm_mlp | eps=0.1 | 2.16% | 0.00% | 1.62% |
| mlp | pgd_mlp | eps=0.1 | 2.16% | 0.00% | 1.62% |
| mlp | fgsm_mlp | eps=0.2 | 48.11% | 0.00% | 49.19% |
| mlp | pgd_mlp | eps=0.2 | 47.57% | 0.54% | 45.95% |
| mlp | fgsm_mlp | eps=0.35 | 50.27% | 0.00% | 49.19% |
| mlp | pgd_mlp | eps=0.35 | 48.11% | 0.54% | 45.95% |
| mlp | adaptive_pgd | eps=0.05,w=0.5 | 1.08% | 1.08% | 0.54% |
| mlp | adaptive_pgd | eps=0.1,w=0.5 | 2.16% | 0.00% | 1.62% |
| mlp | adaptive_pgd | eps=0.2,w=0.5 | 46.49% | 0.00% | 45.41% |
| mlp | adaptive_pgd | eps=0.35,w=0.5 | 47.03% | 0.00% | 45.41% |
| mlp | hopskipjump_lgbm | queries=25 | 1.08% | 0.00% | 2.70% |
| autoencoder | repair_only | eps=0 | 81.25% | 81.25% | 81.25% |
| autoencoder | fgsm_mlp | eps=0.05 | 81.25% | 81.25% | 81.25% |
| autoencoder | pgd_mlp | eps=0.05 | 81.25% | 81.25% | 81.25% |
| autoencoder | fgsm_mlp | eps=0.1 | 85.42% | 0.00% | 81.25% |
| autoencoder | pgd_mlp | eps=0.1 | 85.42% | 0.00% | 81.25% |
| autoencoder | fgsm_mlp | eps=0.2 | 45.83% | 0.00% | 39.58% |
| autoencoder | pgd_mlp | eps=0.2 | 45.83% | 0.00% | 45.83% |
| autoencoder | fgsm_mlp | eps=0.35 | 47.92% | 0.00% | 39.58% |
| autoencoder | pgd_mlp | eps=0.35 | 45.83% | 0.00% | 45.83% |
| autoencoder | adaptive_pgd | eps=0.05,w=0.5 | 81.25% | 81.25% | 81.25% |
| autoencoder | adaptive_pgd | eps=0.1,w=0.5 | 85.42% | 0.00% | 81.25% |
| autoencoder | adaptive_pgd | eps=0.2,w=0.5 | 47.92% | 0.00% | 45.83% |
| autoencoder | adaptive_pgd | eps=0.35,w=0.5 | 47.92% | 0.00% | 45.83% |
| autoencoder | hopskipjump_lgbm | queries=25 | 87.50% | 72.92% | 81.25% |
| isolation_forest | repair_only | eps=0 | 16.09% | 16.09% | 16.09% |
| isolation_forest | fgsm_mlp | eps=0.05 | 19.54% | 19.54% | 18.39% |
| isolation_forest | pgd_mlp | eps=0.05 | 19.54% | 19.54% | 19.54% |
| isolation_forest | fgsm_mlp | eps=0.1 | 20.69% | 0.00% | 19.54% |
| isolation_forest | pgd_mlp | eps=0.1 | 20.69% | 0.00% | 20.69% |
| isolation_forest | fgsm_mlp | eps=0.2 | 19.54% | 0.00% | 16.09% |
| isolation_forest | pgd_mlp | eps=0.2 | 17.24% | 0.00% | 19.54% |
| isolation_forest | fgsm_mlp | eps=0.35 | 22.99% | 0.00% | 14.94% |
| isolation_forest | pgd_mlp | eps=0.35 | 20.69% | 0.00% | 19.54% |
| isolation_forest | adaptive_pgd | eps=0.05,w=0.5 | 19.54% | 19.54% | 19.54% |
| isolation_forest | adaptive_pgd | eps=0.1,w=0.5 | 20.69% | 0.00% | 20.69% |
| isolation_forest | adaptive_pgd | eps=0.2,w=0.5 | 17.24% | 0.00% | 19.54% |
| isolation_forest | adaptive_pgd | eps=0.35,w=0.5 | 20.69% | 0.00% | 19.54% |
| isolation_forest | hopskipjump_lgbm | queries=25 | 12.64% | 6.90% | 12.64% |
| ensemble | repair_only | eps=0 | 0.00% | 0.00% | 0.00% |
| ensemble | fgsm_mlp | eps=0.05 | 63.00% | 63.00% | 59.50% |
| ensemble | pgd_mlp | eps=0.05 | 61.00% | 61.00% | 1.00% |
| ensemble | fgsm_mlp | eps=0.1 | 66.50% | 0.00% | 62.00% |
| ensemble | pgd_mlp | eps=0.1 | 67.50% | 0.50% | 1.50% |
| ensemble | fgsm_mlp | eps=0.2 | 84.50% | 0.00% | 66.00% |
| ensemble | pgd_mlp | eps=0.2 | 75.00% | 0.00% | 2.00% |
| ensemble | fgsm_mlp | eps=0.35 | 88.00% | 0.00% | 68.50% |
| ensemble | pgd_mlp | eps=0.35 | 76.50% | 0.00% | 2.50% |
| ensemble | adaptive_pgd | eps=0.05,w=0.5 | 59.50% | 59.50% | 1.00% |
| ensemble | adaptive_pgd | eps=0.1,w=0.5 | 65.50% | 1.50% | 1.00% |
| ensemble | adaptive_pgd | eps=0.2,w=0.5 | 74.00% | 0.00% | 2.00% |
| ensemble | adaptive_pgd | eps=0.35,w=0.5 | 75.00% | 0.00% | 2.50% |
| ensemble | transfer_mlp_to_tree | eps=0.2 | 75.00% | 0.00% | 2.00% |
| ensemble | hopskipjump_lgbm | queries=25 | 92.00% | 73.50% | 67.00% |

### Seed sensitivity

Seeds: [1337, 2027, 42]; 200 test frauds; black-box budgets [25]. The 95% CI is a t-interval across seeds.

| Target | Attack | Budget | Mean ASR detected | 95% CI | Mean ASR all | 95% CI | Per-seed ASR detected |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| lgbm | repair_only | eps=0 | 0.00% | [0.00%, 0.00%] | 0.00% | [0.00%, 0.00%] | 0.00%, 0.00%, 0.00% |
| lgbm | fgsm_mlp | eps=0.05 | 60.00% | [60.00%, 60.00%] | 60.00% | [60.00%, 60.00%] | 60.00%, 60.00%, 60.00% |
| lgbm | pgd_mlp | eps=0.05 | 1.00% | [1.00%, 1.00%] | 1.00% | [1.00%, 1.00%] | 1.00%, 1.00%, 1.00% |
| lgbm | fgsm_mlp | eps=0.1 | 62.00% | [62.00%, 62.00%] | 62.00% | [62.00%, 62.00%] | 62.00%, 62.00%, 62.00% |
| lgbm | pgd_mlp | eps=0.1 | 1.50% | [1.50%, 1.50%] | 1.50% | [1.50%, 1.50%] | 1.50%, 1.50%, 1.50% |
| lgbm | fgsm_mlp | eps=0.2 | 66.00% | [66.00%, 66.00%] | 66.00% | [66.00%, 66.00%] | 66.00%, 66.00%, 66.00% |
| lgbm | pgd_mlp | eps=0.2 | 2.00% | [2.00%, 2.00%] | 2.00% | [2.00%, 2.00%] | 2.00%, 2.00%, 2.00% |
| lgbm | fgsm_mlp | eps=0.35 | 68.50% | [68.50%, 68.50%] | 68.50% | [68.50%, 68.50%] | 68.50%, 68.50%, 68.50% |
| lgbm | pgd_mlp | eps=0.35 | 2.50% | [2.50%, 2.50%] | 2.50% | [2.50%, 2.50%] | 2.50%, 2.50%, 2.50% |
| lgbm | adaptive_pgd | eps=0.05,w=0.5 | 1.00% | [1.00%, 1.00%] | 1.00% | [1.00%, 1.00%] | 1.00%, 1.00%, 1.00% |
| lgbm | adaptive_pgd | eps=0.1,w=0.5 | 1.00% | [1.00%, 1.00%] | 1.00% | [1.00%, 1.00%] | 1.00%, 1.00%, 1.00% |
| lgbm | adaptive_pgd | eps=0.2,w=0.5 | 2.00% | [2.00%, 2.00%] | 2.00% | [2.00%, 2.00%] | 2.00%, 2.00%, 2.00% |
| lgbm | adaptive_pgd | eps=0.35,w=0.5 | 2.50% | [2.50%, 2.50%] | 2.50% | [2.50%, 2.50%] | 2.50%, 2.50%, 2.50% |
| lgbm | transfer_mlp_to_tree | eps=0.2 | 2.00% | [2.00%, 2.00%] | 2.00% | [2.00%, 2.00%] | 2.00%, 2.00%, 2.00% |
| lgbm | hopskipjump_lgbm | queries=25 | 66.00% | [64.76%, 67.24%] | 66.00% | [64.76%, 67.24%] | 66.50%, 65.50%, 66.00% |
| mlp | repair_only | eps=0 | 0.00% | [0.00%, 0.00%] | 7.00% | [7.00%, 7.00%] | 0.00%, 0.00%, 0.00% |
| mlp | fgsm_mlp | eps=0.05 | 0.54% | [0.54%, 0.54%] | 7.50% | [7.50%, 7.50%] | 0.54%, 0.54%, 0.54% |
| mlp | pgd_mlp | eps=0.05 | 0.54% | [0.54%, 0.54%] | 7.50% | [7.50%, 7.50%] | 0.54%, 0.54%, 0.54% |
| mlp | fgsm_mlp | eps=0.1 | 1.62% | [1.62%, 1.62%] | 8.50% | [8.50%, 8.50%] | 1.62%, 1.62%, 1.62% |
| mlp | pgd_mlp | eps=0.1 | 1.62% | [1.62%, 1.62%] | 8.50% | [8.50%, 8.50%] | 1.62%, 1.62%, 1.62% |
| mlp | fgsm_mlp | eps=0.2 | 49.19% | [49.19%, 49.19%] | 53.00% | [53.00%, 53.00%] | 49.19%, 49.19%, 49.19% |
| mlp | pgd_mlp | eps=0.2 | 45.95% | [45.95%, 45.95%] | 50.00% | [50.00%, 50.00%] | 45.95%, 45.95%, 45.95% |
| mlp | fgsm_mlp | eps=0.35 | 49.19% | [49.19%, 49.19%] | 53.00% | [53.00%, 53.00%] | 49.19%, 49.19%, 49.19% |
| mlp | pgd_mlp | eps=0.35 | 45.95% | [45.95%, 45.95%] | 50.00% | [50.00%, 50.00%] | 45.95%, 45.95%, 45.95% |
| mlp | adaptive_pgd | eps=0.05,w=0.5 | 0.54% | [0.54%, 0.54%] | 7.50% | [7.50%, 7.50%] | 0.54%, 0.54%, 0.54% |
| mlp | adaptive_pgd | eps=0.1,w=0.5 | 1.62% | [1.62%, 1.62%] | 8.50% | [8.50%, 8.50%] | 1.62%, 1.62%, 1.62% |
| mlp | adaptive_pgd | eps=0.2,w=0.5 | 45.41% | [45.41%, 45.41%] | 49.50% | [49.50%, 49.50%] | 45.41%, 45.41%, 45.41% |
| mlp | adaptive_pgd | eps=0.35,w=0.5 | 45.41% | [45.41%, 45.41%] | 49.50% | [49.50%, 49.50%] | 45.41%, 45.41%, 45.41% |
| mlp | hopskipjump_lgbm | queries=25 | 1.98% | [0.00%, 5.36%] | 8.83% | [5.71%, 11.96%] | 0.54%, 2.16%, 3.24% |
| autoencoder | repair_only | eps=0 | 81.25% | [81.25%, 81.25%] | 95.50% | [95.50%, 95.50%] | 81.25%, 81.25%, 81.25% |
| autoencoder | fgsm_mlp | eps=0.05 | 81.25% | [81.25%, 81.25%] | 95.50% | [95.50%, 95.50%] | 81.25%, 81.25%, 81.25% |
| autoencoder | pgd_mlp | eps=0.05 | 81.25% | [81.25%, 81.25%] | 95.50% | [95.50%, 95.50%] | 81.25%, 81.25%, 81.25% |
| autoencoder | fgsm_mlp | eps=0.1 | 81.25% | [81.25%, 81.25%] | 95.50% | [95.50%, 95.50%] | 81.25%, 81.25%, 81.25% |
| autoencoder | pgd_mlp | eps=0.1 | 81.25% | [81.25%, 81.25%] | 95.50% | [95.50%, 95.50%] | 81.25%, 81.25%, 81.25% |
| autoencoder | fgsm_mlp | eps=0.2 | 39.58% | [39.58%, 39.58%] | 49.50% | [49.50%, 49.50%] | 39.58%, 39.58%, 39.58% |
| autoencoder | pgd_mlp | eps=0.2 | 45.83% | [45.83%, 45.83%] | 52.50% | [52.50%, 52.50%] | 45.83%, 45.83%, 45.83% |
| autoencoder | fgsm_mlp | eps=0.35 | 39.58% | [39.58%, 39.58%] | 49.50% | [49.50%, 49.50%] | 39.58%, 39.58%, 39.58% |
| autoencoder | pgd_mlp | eps=0.35 | 45.83% | [45.83%, 45.83%] | 52.50% | [52.50%, 52.50%] | 45.83%, 45.83%, 45.83% |
| autoencoder | adaptive_pgd | eps=0.05,w=0.5 | 81.25% | [81.25%, 81.25%] | 95.50% | [95.50%, 95.50%] | 81.25%, 81.25%, 81.25% |
| autoencoder | adaptive_pgd | eps=0.1,w=0.5 | 81.25% | [81.25%, 81.25%] | 95.50% | [95.50%, 95.50%] | 81.25%, 81.25%, 81.25% |
| autoencoder | adaptive_pgd | eps=0.2,w=0.5 | 45.83% | [45.83%, 45.83%] | 53.00% | [53.00%, 53.00%] | 45.83%, 45.83%, 45.83% |
| autoencoder | adaptive_pgd | eps=0.35,w=0.5 | 45.83% | [45.83%, 45.83%] | 53.00% | [53.00%, 53.00%] | 45.83%, 45.83%, 45.83% |
| autoencoder | hopskipjump_lgbm | queries=25 | 81.25% | [81.25%, 81.25%] | 93.50% | [89.02%, 97.98%] | 81.25%, 81.25%, 81.25% |
| isolation_forest | repair_only | eps=0 | 16.09% | [16.09%, 16.09%] | 63.50% | [63.50%, 63.50%] | 16.09%, 16.09%, 16.09% |
| isolation_forest | fgsm_mlp | eps=0.05 | 18.39% | [18.39%, 18.39%] | 64.50% | [64.50%, 64.50%] | 18.39%, 18.39%, 18.39% |
| isolation_forest | pgd_mlp | eps=0.05 | 19.54% | [19.54%, 19.54%] | 65.00% | [65.00%, 65.00%] | 19.54%, 19.54%, 19.54% |
| isolation_forest | fgsm_mlp | eps=0.1 | 19.54% | [19.54%, 19.54%] | 65.00% | [65.00%, 65.00%] | 19.54%, 19.54%, 19.54% |
| isolation_forest | pgd_mlp | eps=0.1 | 20.69% | [20.69%, 20.69%] | 65.50% | [65.50%, 65.50%] | 20.69%, 20.69%, 20.69% |
| isolation_forest | fgsm_mlp | eps=0.2 | 16.09% | [16.09%, 16.09%] | 36.00% | [36.00%, 36.00%] | 16.09%, 16.09%, 16.09% |
| isolation_forest | pgd_mlp | eps=0.2 | 19.54% | [19.54%, 19.54%] | 40.50% | [40.50%, 40.50%] | 19.54%, 19.54%, 19.54% |
| isolation_forest | fgsm_mlp | eps=0.35 | 14.94% | [14.94%, 14.94%] | 35.50% | [35.50%, 35.50%] | 14.94%, 14.94%, 14.94% |
| isolation_forest | pgd_mlp | eps=0.35 | 19.54% | [19.54%, 19.54%] | 40.00% | [40.00%, 40.00%] | 19.54%, 19.54%, 19.54% |
| isolation_forest | adaptive_pgd | eps=0.05,w=0.5 | 19.54% | [19.54%, 19.54%] | 65.00% | [65.00%, 65.00%] | 19.54%, 19.54%, 19.54% |
| isolation_forest | adaptive_pgd | eps=0.1,w=0.5 | 20.69% | [20.69%, 20.69%] | 65.50% | [65.50%, 65.50%] | 20.69%, 20.69%, 20.69% |
| isolation_forest | adaptive_pgd | eps=0.2,w=0.5 | 19.54% | [19.54%, 19.54%] | 41.00% | [41.00%, 41.00%] | 19.54%, 19.54%, 19.54% |
| isolation_forest | adaptive_pgd | eps=0.35,w=0.5 | 19.54% | [19.54%, 19.54%] | 40.50% | [40.50%, 40.50%] | 19.54%, 19.54%, 19.54% |
| isolation_forest | hopskipjump_lgbm | queries=25 | 13.03% | [3.85%, 22.21%] | 59.00% | [51.55%, 66.45%] | 10.34%, 17.24%, 11.49% |
| ensemble | repair_only | eps=0 | 0.00% | [0.00%, 0.00%] | 0.00% | [0.00%, 0.00%] | 0.00%, 0.00%, 0.00% |
| ensemble | fgsm_mlp | eps=0.05 | 59.50% | [59.50%, 59.50%] | 59.50% | [59.50%, 59.50%] | 59.50%, 59.50%, 59.50% |
| ensemble | pgd_mlp | eps=0.05 | 1.00% | [1.00%, 1.00%] | 1.00% | [1.00%, 1.00%] | 1.00%, 1.00%, 1.00% |
| ensemble | fgsm_mlp | eps=0.1 | 62.00% | [62.00%, 62.00%] | 62.00% | [62.00%, 62.00%] | 62.00%, 62.00%, 62.00% |
| ensemble | pgd_mlp | eps=0.1 | 1.50% | [1.50%, 1.50%] | 1.50% | [1.50%, 1.50%] | 1.50%, 1.50%, 1.50% |
| ensemble | fgsm_mlp | eps=0.2 | 66.00% | [66.00%, 66.00%] | 66.00% | [66.00%, 66.00%] | 66.00%, 66.00%, 66.00% |
| ensemble | pgd_mlp | eps=0.2 | 2.00% | [2.00%, 2.00%] | 2.00% | [2.00%, 2.00%] | 2.00%, 2.00%, 2.00% |
| ensemble | fgsm_mlp | eps=0.35 | 68.50% | [68.50%, 68.50%] | 68.50% | [68.50%, 68.50%] | 68.50%, 68.50%, 68.50% |
| ensemble | pgd_mlp | eps=0.35 | 2.50% | [2.50%, 2.50%] | 2.50% | [2.50%, 2.50%] | 2.50%, 2.50%, 2.50% |
| ensemble | adaptive_pgd | eps=0.05,w=0.5 | 1.00% | [1.00%, 1.00%] | 1.00% | [1.00%, 1.00%] | 1.00%, 1.00%, 1.00% |
| ensemble | adaptive_pgd | eps=0.1,w=0.5 | 1.00% | [1.00%, 1.00%] | 1.00% | [1.00%, 1.00%] | 1.00%, 1.00%, 1.00% |
| ensemble | adaptive_pgd | eps=0.2,w=0.5 | 2.00% | [2.00%, 2.00%] | 2.00% | [2.00%, 2.00%] | 2.00%, 2.00%, 2.00% |
| ensemble | adaptive_pgd | eps=0.35,w=0.5 | 2.50% | [2.50%, 2.50%] | 2.50% | [2.50%, 2.50%] | 2.50%, 2.50%, 2.50% |
| ensemble | transfer_mlp_to_tree | eps=0.2 | 2.00% | [2.00%, 2.00%] | 2.00% | [2.00%, 2.00%] | 2.00%, 2.00%, 2.00% |
| ensemble | hopskipjump_lgbm | queries=25 | 65.83% | [64.40%, 67.27%] | 65.83% | [64.40%, 67.27%] | 66.50%, 65.50%, 65.50% |

### Ensemble fusion rules

| Rule | Threshold | Test PR-AUC | Test recall | Test FPR | Test precision | Test cost / 1k |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| weighted | 5519.104299 | 0.9995 | 0.9998 | 0.0019 | 0.7009 | 123.74 |
| max | 10033.874263 | 0.9995 | 0.9998 | 0.0019 | 0.7009 | 123.74 |
| any | 0.500000 | 0.1097 | 1.0000 | 0.0355 | 0.1097 | 283.00 |

| Rule | Attack | ASR detected | ASR all | Detected before | Queries / sample |
| --- | --- | ---: | ---: | ---: | ---: |
| weighted | shared_hopskipjump_lgbm | 65.50% | 65.50% | 200 / 200 | 75.3 |
| weighted | transfer_pgd_mlp | 3.50% | 3.50% | 200 / 200 | 0.0 |
| weighted | adaptive_hopskipjump | 73.50% | 73.50% | 200 / 200 | 83.9 |
| max | shared_hopskipjump_lgbm | 65.50% | 65.50% | 200 / 200 | 75.3 |
| max | transfer_pgd_mlp | 3.50% | 3.50% | 200 / 200 | 0.0 |
| max | adaptive_hopskipjump | 71.50% | 71.50% | 200 / 200 | 81.2 |
| any | shared_hopskipjump_lgbm | 5.50% | 5.50% | 200 / 200 | 75.3 |
| any | transfer_pgd_mlp | 0.00% | 0.00% | 200 / 200 | 0.0 |
| any | adaptive_hopskipjump | 11.50% | 11.50% | 200 / 200 | 21.0 |

### Query-probing detector

Window 20 queries, near-duplicate L2 distance < 0.5 in standardised feature space, flag at >= 5 close earlier queries, action `block`.

Sample sizes: legitimate replay subsamples whole account histories up to 100,000 queries; unmonitored HopSkipJump uses 200 frauds, monitored uses 100, spreading uses 100.

| Setting | Samples | ASR detected | Run detection rate | Identity flag rate | Row flag rate | Blocked queries |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Legitimate replay (test) | 100,000 rows of 914,611 | - | - | 0.00% | 0.00% | 0 / 100,000 |
| HopSkipJump Unmonitored | 200 | 67.00% | n/a | - | - | 0 |
| HopSkipJump Monitored (one account) | 100 | 0.00% | 0.6300 | - | - | 12,063 |
| HopSkipJump Monitoring + spreading | 100 | 63.00% | n/a | - | - | 0 |

Spreading attacker cost: 14.97 identities per transaction (23.76 per evasion, 14970.0 per 1,000 frauds; quota 5 queries per identity).

### Iterative adversarial training

| Model | Threshold | Test recall | Test FPR | Test precision | Test cost / 1k | FP / FN | Review cost | Missed-amount cost (capped) | ASR detected |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Clean LightGBM | 0.000003 | 0.9998 | 0.0102 | 0.2996 | 190.38 | 9,361 / 1 | 74888.00 | 100000.00 | 62.00% |
| 1,000-row slice | 1.000000 | 0.9863 | 0.0001 | 0.9729 | 4573.05 | 110 / 55 | 880.00 | 4200000.00 | 69.70% |
| Iterative (3 rounds) | 0.000025 | 0.9998 | 0.0019 | 0.6997 | 123.83 | 1,719 / 1 | 13752.00 | 100000.00 | 85.00% |

| Round | Cumulative evasions | Fit rows | Fit frauds | Threshold | Val cost / 1k |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 25 | 4,463,612 | 3,668 | 0.000032 | 15.45 |
| 2 | 50 | 4,463,637 | 3,693 | 0.000022 | 15.45 |
| 3 | 75 | 4,463,662 | 3,718 | 0.000025 | 15.45 |

Earlier published 1,000-row slice (from `results/defence_results.json`): test cost / 1k moved 123.74 -> 1102.86; missed frauds 1 -> 21; false alarms 1709 -> 1638; ASR detected 89.20% -> 84.02%.

### Feature hardening

| Mutable feature | Mean |score change| | Median |score change| | Legitimate median |
| --- | ---: | ---: | ---: |
| error_orig | 0.8151 | 1.0000 | -69038.2891 |
| type_CASH_OUT | 0.1691 | 0.0000 | 0.0000 |
| log_amount | 0.0306 | 0.0000 | 11.2219 |
| error_dest | 0.0241 | 0.0000 | 3429.0400 |
| log_orig_balance | 0.0153 | 0.0000 | 9.5478 |
| type_TRANSFER | 0.0136 | 0.0000 | 0.0000 |
| log_dest_balance | 0.0135 | 0.0000 | 11.8234 |
| amount_to_orig_balance | 0.0030 | 0.0000 | 6.4970 |
| hour_cos | 0.0028 | 0.0000 | -0.5000 |
| hour_sin | 0.0015 | 0.0000 | -0.7071 |

| Variant | Threshold | Test recall | Test FPR | Test precision | Test cost / 1k | Adaptive ASR detected |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| clean | 0.000003 | 0.9998 | 0.0102 | 0.2996 | 190.38 | 62.50% |
| drop_top1 | 0.000013 | 0.9990 | 0.0019 | 0.6924 | 402.20 | 82.00% |
| drop_top3 | 0.000216 | 0.9990 | 0.0018 | 0.7094 | 347.19 | 88.00% |
| cap_top3 | 0.000024 | 0.9998 | 0.0019 | 0.7009 | 123.74 | 69.50% |

### Poisoning (label-flip and backdoor)

Trigger: type=TRANSFER; oldbalanceOrg>=amount; oldbalanceDest=0; newbalanceDest=amount. Defence: remove legit-labelled rows with IsolationForest score above q99.9 of clean legit training rows, and fraud-labelled rows scoring below the clean legit median.

| Scenario | Clean recall | Clean precision | Clean FPR | Clean cost / 1k | Adaptive ASR | Backdoor bypass (all) | Rows removed | Filtered recall | Filtered cost / 1k | Filtered ASR | Filtered backdoor bypass |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| label_flip_1pct | 0.9998 | 0.6763 | 0.0021 | 125.55 | 64.00% | 0.02% | 3,146 | 0.9983 | 453.95 | 78.00% | 1.20% |
| label_flip_5pct | 0.9993 | 0.6965 | 0.0019 | 124.05 | 46.50% | 0.17% | 13,076 | 0.9978 | 128.52 | 51.50% | 0.15% |
| backdoor_1pct | 1.0000 | 0.7103 | 0.0018 | 14.23 | 61.00% | 0.02% | 698 | 1.0000 | 17.17 | 63.50% | 0.02% |
| backdoor_5pct | 1.0000 | 0.7084 | 0.0018 | 14.36 | 75.00% | 2.05% | 699 | 1.0000 | 17.30 | 62.00% | 0.02% |

### Adversarial training slice (legacy Phase 2)

Adaptive attack: `adaptive_hopskipjump`, query budget 25, 1,000 test frauds. Adversarial training examples: 1,000 training frauds.

| Model | Threshold | Test PR-AUC | Test Recall | Test Precision | Test Recall @ 0.1% FPR | Test Cost / 1k | ASR (detected frauds) | ASR (all frauds) | Detected before |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| lgbm (clean) | 0.000024 | 0.9995 | 0.9998 | 0.7009 | 0.9998 | 123.74 | 89.20% | 89.20% | 1,000 / 1,000 |
| lgbm (adversarial training) | 0.000005 | 0.9727 | 0.9948 | 0.7087 | 0.9948 | 1102.86 | 84.02% | 83.80% | 995 / 1,000 |

<!-- DEFENCES:END -->

## Results

<!-- RESULTS:START -->
Results generated from `results/baseline_metrics.json` (commit `e82e61b7cea48e1f6050e53820d08de19b26697c`, 2026-12-08T04:13:22+00:00).

## Time-aware splits

| Split | Rows | Frauds | Fraud rate | Steps |
| --- | ---: | ---: | ---: | --- |
| train | 4,463,587 | 3,643 | 0.082% | 1–323 |
| val | 980,416 | 564 | 0.058% | 324–378 |
| test | 918,617 | 4,006 | 0.436% | 379–743 |


## Test-set detection quality

| Detector | PR-AUC | ROC-AUC | Recall @ 1% FPR | Recall @ 0.1% FPR | Precision | Recall | Cost / 1k txns |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| lgbm | 0.9995 | 0.9998 | 0.9998 | 0.9998 | 0.7009 | 0.9998 | 123.74 |
| mlp | 0.8242 | 0.9914 | 0.8962 | 0.7541 | 0.0604 | 0.9818 | 4837.11 |
| autoencoder | 0.1096 | 0.9026 | 0.2693 | 0.0000 | 0.0077 | 0.9688 | 15202.65 |
| isolation_forest | 0.1168 | 0.9112 | 0.4738 | 0.0000 | 0.0051 | 0.9938 | 9052.23 |
| ensemble | 0.9995 | 1.0000 | 0.9998 | 0.9998 | 0.7009 | 0.9998 | 123.74 |


## Frozen thresholds and cost

| Detector | Threshold | Val cost / 1k | Test cost / 1k | Val PR-AUC | Test PR-AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| lgbm | 0.000024 | 15.45 | 123.74 | 0.9911 | 0.9995 |
| mlp | 0.122934 | 876.58 | 4837.11 | 0.6754 | 0.8242 |
| autoencoder | 0.002360 | 5388.91 | 15202.65 | 0.0124 | 0.1096 |
| isolation_forest | 0.038497 | 6652.03 | 9052.23 | 0.0139 | 0.1168 |
| ensemble | 5519.104299 | 15.45 | 123.74 | 0.9945 | 0.9995 |


## Attack success rate (fraction of frauds pushed below the frozen threshold)

| Target | Attack | Budget | Queries / sample | ASR (detected frauds) | ASR (all frauds) | Detected before |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| lgbm | repair_only | eps=0 | — | 0.02% | 0.02% | 4,005 / 4,006 |
| lgbm | fgsm_mlp | eps=0.05 | — | 1.20% | 1.20% | 4,005 / 4,006 |
| lgbm | fgsm_mlp | eps=0.1 | — | 1.30% | 1.30% | 4,005 / 4,006 |
| lgbm | fgsm_mlp | eps=0.2 | — | 1.17% | 1.17% | 4,005 / 4,006 |
| lgbm | fgsm_mlp | eps=0.35 | — | 1.45% | 1.45% | 4,005 / 4,006 |
| lgbm | pgd_mlp | eps=0.05 | — | 0.02% | 0.02% | 4,005 / 4,006 |
| lgbm | pgd_mlp | eps=0.1 | — | 0.02% | 0.02% | 4,005 / 4,006 |
| lgbm | pgd_mlp | eps=0.2 | — | 0.17% | 0.17% | 4,005 / 4,006 |
| lgbm | pgd_mlp | eps=0.35 | — | 0.17% | 0.17% | 4,005 / 4,006 |
| lgbm | adaptive_pgd | eps=0.05,w=0.5 | — | 0.02% | 0.02% | 4,005 / 4,006 |
| lgbm | adaptive_pgd | eps=0.1,w=0.5 | — | 0.05% | 0.05% | 4,005 / 4,006 |
| lgbm | adaptive_pgd | eps=0.2,w=0.5 | — | 0.07% | 0.07% | 4,005 / 4,006 |
| lgbm | adaptive_pgd | eps=0.35,w=0.5 | — | 0.07% | 0.07% | 4,005 / 4,006 |
| lgbm | hopskipjump_lgbm | queries=25 | 100 | 90.74% | 90.74% | 4,005 / 4,006 |
| lgbm | hopskipjump_lgbm | queries=50 | 345 | 93.21% | 93.21% | 4,005 / 4,006 |
| lgbm | hopskipjump_lgbm | queries=100 | 1,340 | 94.21% | 94.21% | 4,005 / 4,006 |
| lgbm | transfer_mlp_to_tree | eps=0.2 | — | 0.17% | 0.17% | 4,005 / 4,006 |
| mlp | repair_only | eps=0 | — | 0.00% | 1.52% | 3,933 / 4,006 |
| mlp | fgsm_mlp | eps=0.05 | — | 0.53% | 2.05% | 3,933 / 4,006 |
| mlp | fgsm_mlp | eps=0.1 | — | 0.89% | 2.40% | 3,933 / 4,006 |
| mlp | fgsm_mlp | eps=0.2 | — | 48.67% | 49.43% | 3,933 / 4,006 |
| mlp | fgsm_mlp | eps=0.35 | — | 49.25% | 50.00% | 3,933 / 4,006 |
| mlp | pgd_mlp | eps=0.05 | — | 0.53% | 2.05% | 3,933 / 4,006 |
| mlp | pgd_mlp | eps=0.1 | — | 0.89% | 2.40% | 3,933 / 4,006 |
| mlp | pgd_mlp | eps=0.2 | — | 46.66% | 47.45% | 3,933 / 4,006 |
| mlp | pgd_mlp | eps=0.35 | — | 46.89% | 47.68% | 3,933 / 4,006 |
| mlp | adaptive_pgd | eps=0.05,w=0.5 | — | 0.53% | 2.05% | 3,933 / 4,006 |
| mlp | adaptive_pgd | eps=0.1,w=0.5 | — | 0.86% | 2.37% | 3,933 / 4,006 |
| mlp | adaptive_pgd | eps=0.2,w=0.5 | — | 44.88% | 45.68% | 3,933 / 4,006 |
| mlp | adaptive_pgd | eps=0.35,w=0.5 | — | 45.11% | 45.91% | 3,933 / 4,006 |
| mlp | hopskipjump_lgbm | queries=25 | 100 | 0.94% | 2.42% | 3,933 / 4,006 |
| mlp | hopskipjump_lgbm | queries=50 | 345 | 0.48% | 2.00% | 3,933 / 4,006 |
| mlp | hopskipjump_lgbm | queries=100 | 1,340 | 0.53% | 2.05% | 3,933 / 4,006 |
| autoencoder | repair_only | eps=0 | — | 0.03% | 3.15% | 3,881 / 4,006 |
| autoencoder | fgsm_mlp | eps=0.05 | — | 0.28% | 3.05% | 3,881 / 4,006 |
| autoencoder | fgsm_mlp | eps=0.1 | — | 0.77% | 3.25% | 3,881 / 4,006 |
| autoencoder | fgsm_mlp | eps=0.2 | — | 0.85% | 1.85% | 3,881 / 4,006 |
| autoencoder | fgsm_mlp | eps=0.35 | — | 1.21% | 2.07% | 3,881 / 4,006 |
| autoencoder | pgd_mlp | eps=0.05 | — | 0.28% | 3.05% | 3,881 / 4,006 |
| autoencoder | pgd_mlp | eps=0.1 | — | 0.77% | 3.25% | 3,881 / 4,006 |
| autoencoder | pgd_mlp | eps=0.2 | — | 1.00% | 2.12% | 3,881 / 4,006 |
| autoencoder | pgd_mlp | eps=0.35 | — | 1.11% | 2.20% | 3,881 / 4,006 |
| autoencoder | adaptive_pgd | eps=0.05,w=0.5 | — | 0.28% | 3.05% | 3,881 / 4,006 |
| autoencoder | adaptive_pgd | eps=0.1,w=0.5 | — | 0.77% | 3.25% | 3,881 / 4,006 |
| autoencoder | adaptive_pgd | eps=0.2,w=0.5 | — | 1.00% | 2.17% | 3,881 / 4,006 |
| autoencoder | adaptive_pgd | eps=0.35,w=0.5 | — | 1.13% | 2.25% | 3,881 / 4,006 |
| autoencoder | hopskipjump_lgbm | queries=25 | 100 | 0.28% | 2.95% | 3,881 / 4,006 |
| autoencoder | hopskipjump_lgbm | queries=50 | 345 | 0.26% | 3.10% | 3,881 / 4,006 |
| autoencoder | hopskipjump_lgbm | queries=100 | 1,340 | 0.31% | 3.05% | 3,881 / 4,006 |
| isolation_forest | repair_only | eps=0 | — | 0.00% | 0.62% | 3,981 / 4,006 |
| isolation_forest | fgsm_mlp | eps=0.05 | — | 0.08% | 0.62% | 3,981 / 4,006 |
| isolation_forest | fgsm_mlp | eps=0.1 | — | 0.20% | 0.57% | 3,981 / 4,006 |
| isolation_forest | fgsm_mlp | eps=0.2 | — | 0.40% | 0.50% | 3,981 / 4,006 |
| isolation_forest | fgsm_mlp | eps=0.35 | — | 0.43% | 0.42% | 3,981 / 4,006 |
| isolation_forest | pgd_mlp | eps=0.05 | — | 0.08% | 0.62% | 3,981 / 4,006 |
| isolation_forest | pgd_mlp | eps=0.1 | — | 0.20% | 0.57% | 3,981 / 4,006 |
| isolation_forest | pgd_mlp | eps=0.2 | — | 0.40% | 0.55% | 3,981 / 4,006 |
| isolation_forest | pgd_mlp | eps=0.35 | — | 0.43% | 0.57% | 3,981 / 4,006 |
| isolation_forest | adaptive_pgd | eps=0.05,w=0.5 | — | 0.08% | 0.62% | 3,981 / 4,006 |
| isolation_forest | adaptive_pgd | eps=0.1,w=0.5 | — | 0.20% | 0.57% | 3,981 / 4,006 |
| isolation_forest | adaptive_pgd | eps=0.2,w=0.5 | — | 0.43% | 0.57% | 3,981 / 4,006 |
| isolation_forest | adaptive_pgd | eps=0.35,w=0.5 | — | 0.45% | 0.60% | 3,981 / 4,006 |
| isolation_forest | hopskipjump_lgbm | queries=25 | 100 | 0.05% | 0.62% | 3,981 / 4,006 |
| isolation_forest | hopskipjump_lgbm | queries=50 | 345 | 0.08% | 0.65% | 3,981 / 4,006 |
| isolation_forest | hopskipjump_lgbm | queries=100 | 1,340 | 0.03% | 0.60% | 3,981 / 4,006 |
| ensemble | repair_only | eps=0 | — | 0.02% | 0.02% | 4,005 / 4,006 |
| ensemble | fgsm_mlp | eps=0.05 | — | 1.20% | 1.20% | 4,005 / 4,006 |
| ensemble | fgsm_mlp | eps=0.1 | — | 1.30% | 1.30% | 4,005 / 4,006 |
| ensemble | fgsm_mlp | eps=0.2 | — | 1.17% | 1.17% | 4,005 / 4,006 |
| ensemble | fgsm_mlp | eps=0.35 | — | 1.45% | 1.45% | 4,005 / 4,006 |
| ensemble | pgd_mlp | eps=0.05 | — | 0.02% | 0.02% | 4,005 / 4,006 |
| ensemble | pgd_mlp | eps=0.1 | — | 0.02% | 0.02% | 4,005 / 4,006 |
| ensemble | pgd_mlp | eps=0.2 | — | 0.17% | 0.17% | 4,005 / 4,006 |
| ensemble | pgd_mlp | eps=0.35 | — | 0.17% | 0.17% | 4,005 / 4,006 |
| ensemble | adaptive_pgd | eps=0.05,w=0.5 | — | 0.02% | 0.02% | 4,005 / 4,006 |
| ensemble | adaptive_pgd | eps=0.1,w=0.5 | — | 0.05% | 0.05% | 4,005 / 4,006 |
| ensemble | adaptive_pgd | eps=0.2,w=0.5 | — | 0.07% | 0.07% | 4,005 / 4,006 |
| ensemble | adaptive_pgd | eps=0.35,w=0.5 | — | 0.07% | 0.07% | 4,005 / 4,006 |
| ensemble | hopskipjump_lgbm | queries=25 | 100 | 90.71% | 90.71% | 4,005 / 4,006 |
| ensemble | hopskipjump_lgbm | queries=50 | 345 | 93.18% | 93.19% | 4,005 / 4,006 |
| ensemble | hopskipjump_lgbm | queries=100 | 1,340 | 94.21% | 94.21% | 4,005 / 4,006 |
| ensemble | transfer_mlp_to_tree | eps=0.2 | — | 0.17% | 0.17% | 4,005 / 4,006 |

ASR (detected frauds) counts only frauds the detector caught before the
attack, which is the honest denominator for evasion.
<!-- RESULTS:END -->

## Phase 3: secure gateway, ledger and dashboard

```
React dashboard (/ui, Vite + TypeScript + Tailwind)
   │  X-API-Key (service / analyst / admin) · Idempotency-Key
   ▼
FastAPI gateway (ghostwire/api)
   ├─ auth + roles + per-key rate limit (auth.py)
   ├─ query monitor + ensemble  ──► APPROVE | REVIEW | BLOCK (gateway.py)
   ├─ SQLAlchemy store: sqlite (default) or Postgres (docker-compose)
   │    api_keys · transactions · decisions · cases · ledger_blocks
   ├─ Ed25519 hash-chained ledger (ledger.py) ──► GET /v1/ledger/verify
   ├─ analyst cases + TreeSHAP explanations (explain.py)
   └─ attack lab (ghostwire/lab/attack_lab.py) ──► PGD / HSJ live, ASR OFF vs ON
```

- **Auth and roles.** API keys are stored as SHA-256 hashes in `api_keys`. Roles are
  ordered `service < analyst < admin`. Every key has a per-minute sliding-window rate
  limit; over-limit calls return `429` with `Retry-After`.
- **Idempotency and validation.** `POST /v1/transactions` accepts an `Idempotency-Key`
  header; a repeated key from the same API key returns the stored decision with
  `replayed: true`. The request schema forbids extra fields.
- **Transactions and decisions.** `POST /v1/transactions` runs the query monitor and the
  ensemble, then returns `APPROVE`, `REVIEW` or `BLOCK` with the score, frozen
  threshold, model version and artifact sha256. The review band is
  `[0.5 × threshold, threshold)`; a query-monitor probing flag blocks the transaction.
  APPROVE appends a ledger block. REVIEW and BLOCK create a case with a TreeSHAP
  explanation of the LightGBM detector.
- **Tamper-evident ledger.** Each block hashes `index, tx_hash, decision,
  model_version, model_sha256, timestamp, prev_hash` with SHA-256 and is signed with
  Ed25519. `GET /v1/ledger/verify` recomputes the whole chain and reports the first
  broken block. `POST /v1/ledger/tamper` tampers with a block on an in-memory copy only.
- **Analyst cases.** List, view, approve and reject cases. Feedback and the analyst note
  are stored on the case for retraining. A case approval appends a `CASE_APPROVE` block.
- **Dashboard (`ui/`).** Five pages: Live Monitor, Case Queue (SHAP bar chart,
  approve/reject), Attack Lab (PGD or HopSkipJump, ASR OFF vs ON, ASR vs query budget),
  Ledger (verify chain, tamper demo on a copy, model hash per block) and Model Cards
  (metrics read from `results/*.json`). Every number on screen comes from a live API call.
- **CORS** is locked to `GHOSTWIRE_UI_ORIGIN` (comma-separated; default
  `http://localhost:5173,http://127.0.0.1:5173`).

### Run locally

```bash
pip install -e .                     # Python >= 3.11, includes gateway dependencies
make gateway-serve                   # API on 127.0.0.1:8000
cd ui && npm install && npm run dev  # dashboard on http://localhost:5173
python scripts/seed_demo.py          # seed real test-split rows, run a sample PGD attack
```

Open <http://localhost:5173>. Put an API key in the header field (it is stored in the
browser's localStorage).

### Run with Docker

```bash
make up      # docker compose up --build -d (api :8000, ui :5173, postgres :5432)
make demo    # seed the running API and run a sample attack
make down
```

The compose file mounts `data/`, `models_store/` and `results/` from the host. The
first `make demo` builds `data/processed/attack_lab_samples.json` (80 real test-split
fraud rows) when it is missing; this needs the prepared PaySim data.

| Role | Env var | Demo default | Can do |
| --- | --- | --- | --- |
| service | `GHOSTWIRE_SERVICE_KEY` | `gw_service_demo_key` | submit and list transactions, read ledger, verify chain, model cards |
| analyst | `GHOSTWIRE_ANALYST_KEY` | `gw_analyst_demo_key` | service actions + case queue, approve/reject, attack lab |
| admin | `GHOSTWIRE_ADMIN_KEY` | `gw_admin_demo_key` | every route, including the tamper demo |

Other settings: `GHOSTWIRE_DATABASE_URL` (default `sqlite:///./ghostwire_gateway.db`;
compose sets a Postgres URL), `GHOSTWIRE_UI_ORIGIN`, `GHOSTWIRE_LEDGER_KEY_PATH`,
`GHOSTWIRE_RESULTS_DIR`, `GHOSTWIRE_REVIEW_RATIO`.

### Gateway API

| Method | Path | Minimum role | Purpose |
| --- | --- | --- | --- |
| GET | `/v1/health` | public | model hashes and readiness |
| POST | `/v1/score` | public | Phase 1 detector scores |
| GET | `/v1/auth/me` | service | role and rate limit of the presented key |
| POST | `/v1/transactions` | service | score + decide + persist (APPROVE / REVIEW / BLOCK) |
| GET | `/v1/transactions` | service | latest transactions (live monitor) |
| GET | `/v1/cases` | analyst | list cases |
| GET | `/v1/cases/{id}` | analyst | case detail with SHAP explanation |
| POST | `/v1/cases/{id}/approve` | analyst | approve, store feedback, append ledger block |
| POST | `/v1/cases/{id}/reject` | analyst | reject and store feedback |
| GET | `/v1/ledger` | service | ledger blocks |
| GET | `/v1/ledger/verify` | service | recompute chain, verify signatures, find first broken block |
| POST | `/v1/ledger/tamper` | admin | tamper demo on an in-memory copy |
| GET | `/v1/models/cards` | service | model-card metrics from `results/*.json` |
| GET | `/v1/attack-lab/status` | analyst | whether attack sample data is ready |
| POST | `/v1/attack-lab/run` | analyst | run PGD or HopSkipJump live, ASR OFF vs ON |

## Screenshots

Placeholders — add screenshots to `docs/screenshots/`:

| Page | File | Shows |
| --- | --- | --- |
| Live Monitor | `docs/screenshots/live-monitor.png` | transaction stream, verdicts, probing alerts |
| Case Queue | `docs/screenshots/case-queue.png` | case detail with SHAP bar chart and decisions |
| Attack Lab | `docs/screenshots/attack-lab.png` | ASR OFF vs ON and ASR vs query budget |
| Ledger | `docs/screenshots/ledger.png` | blocks, verify result, tamper demo on a copy |
| Model Cards | `docs/screenshots/model-cards.png` | baseline, attack and defence metrics |

## API

```bash
make serve           # uvicorn on 127.0.0.1:8000
curl -s localhost:8000/v1/health
```

`POST /v1/score` takes one transaction and returns the per-detector scores, the frozen
thresholds, the decision model and the verdict. The service loads the model manifests,
re-hashes every artifact on start-up and reports the hashes in `/v1/health`, so a
swapped or stale model is visible.

## Known limitations

- **PaySim is synthetic.** Its fraud is a narrow generator-specific rule family, so
  absolute detection quality is optimistic compared to real payment traffic. The
  pipeline itself is dataset-agnostic.
- **The white-box attack cannot move velocity features.** The 24-hour history terms are
  step functions of `step` with zero gradient, so the gradient attacks treat them as
  frozen; the black-box attack re-queries the history and can move them. ASR numbers are
  therefore not directly comparable across those two budgets, and both are reported.
- **Attack success is measured against frozen thresholds**, not against a re-tuned
  model. A defender who re-tunes after seeing the attack would recover some recall; that
  is a later-phase experiment.
- **Black-box samples default to the full test-fraud set** ( `--blackbox-samples 0` ). For quick runs, cap with `--blackbox-samples N`; the cap and the exact count are recorded in `attack_results.json`.
- **HopSkipJump's query budget is nominal.** ART's `max_eval` is a per-iteration budget,
  so a run labelled `queries=100` spends more queries per sample than that label. The
  measured number is reported next to every point; ASR is plotted against the label,
  not the spend.
- **Defences are evaluated in separate slices.** Each Phase 2 stage is reported in
  the generated Defences section. A stage with no result file is shown as
  "not yet run".

Phase 3 gaps:

- **Attack lab is bounded and in-process.** It runs on the API's loaded detectors and
  thresholds (the same scoring path as `POST /v1/transactions`) and uses at most 80
  real test-split fraud rows. PGD is fast; HopSkipJump takes about 5 seconds per sample
  per query budget.
- **Rate limits are per process.** The sliding window lives in memory; multiple API
  replicas would need a shared store such as Redis.
- **Ledger key is a local file.** The Ed25519 private key is created under
  `models_store/`; a production deployment should use a KMS or HSM.
- **No schema migrations.** Tables are created with SQLAlchemy `create_all`.
- **SHAP covers LightGBM only.** Case explanations use the LightGBM detector while the
  verdict uses the ensemble.
- **Idempotency has no TTL** and is scoped per API key.



## Limitations

- **PaySim is easy and dominated by balance-consistency features.** The synthetic
  dataset has simple rules (e.g. `newbalanceOrig == oldbalanceOrg - amount`) that
  engineered features capture perfectly; real-world transaction data would likely
  present a harder detection problem.
- **Synthetic data.** All experiments use the PaySim simulated dataset, which may
  not generalize to real banking fraud patterns.
- **Small attack sample sizes.** Adaptive HSJ and other black-box attacks use limited
  query budgets (25-50) and 1-3 seeds, so ASR estimates have wide confidence intervals.
- **Single-threat model.** The fraud-utility constraint and attack space are fixed;
  different threat assumptions would change the results substantially.
- **No test-time adversarial training.** Defences are evaluated only against the
  current attack suite; new attack methods would require retraining and reevaluation.## Layout

```
ghostwire/data        schema, load, time-aware split, Kaggle download, synthetic fixture
ghostwire/features    causal feature pipeline + differentiable raw→feature transform
ghostwire/models      LightGBM, MLP, autoencoder, IsolationForest, ensemble, manifests
ghostwire/eval        metrics, cost model, harness, plots, table rendering
ghostwire/attacks     threat model, raw-space encoder, FGSM/PGD, HopSkipJump, runner
ghostwire/api         FastAPI scoring service over the frozen artifacts
configs/              data, models, eval and threat-model configuration
scripts/              one thin CLI per pipeline stage
docs/                 DATA.md, FEATURES.md, THREAT_MODEL.md, generated RESULTS.md
```

## Licence

MIT. PaySim is CC BY-SA 4.0 and is not included in this repository.
