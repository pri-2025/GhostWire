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
**Phase 4 complete** — ISO 20022 `pacs.008` ingest with a free-text `memo` (never a detector feature), an advisory analyst copilot with layered prompt-injection defences, prompt-injection evaluation tooling, UI panels for the copilot and prompt injection, a technical report skeleton and a demo storyboard.

The detection pipeline, attack suite and API are implemented and unit-tested. Every
number below comes from the JSON files in `results/`; `make render` regenerates the
results block and the Defences section from those files.

## Architecture (full pipeline)

```mermaid
flowchart TD
    A[ISO 20022 pacs.008 XML<br/>POST /v1/transactions/iso20022] --> C
    B[JSON transaction + memo<br/>POST /v1/transactions] --> C
    C[Gateway auth: API key, role, rate limit, idempotency] --> D[Query-probing monitor]
    D --> E[Causal feature pipeline<br/>memo is never a feature]
    E --> F[Detectors: LightGBM, MLP, autoencoder,<br/>IsolationForest, percentile ensemble]
    F --> G[Frozen thresholds -> APPROVE / REVIEW / BLOCK]
    G --> H[(SQLite / Postgres:<br/>transactions, decisions, cases)]
    G --> I[Ed25519 hash-chained ledger]
    H --> J[Analyst case queue + TreeSHAP]
    H --> K[Advisory copilot<br/>no tools, cannot change verdict]
    M[Untrusted memo] --> N[1 Sanitise] --> O[2 Injection detector<br/>flagged memo withheld] --> P[3 Isolation / spotlighting] --> K
    K --> Q[LLM provider: anthropic / openai_compatible /<br/>gemini / ollama / mock]
    Q --> R[4 Output validation: strict JSON, no URLs,<br/>no forbidden phrases, length caps]
    R --> S[5 Deterministic template fallback]
    R --> T[Advisory JSON to analyst<br/>recommended_action = detector verdict]
    G --> U[Attack Lab: PGD / HopSkipJump evasion<br/>and prompt-injection demo]
```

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

Sample sizes: train 20,000 rows (max_train_rows=20,000), test 918,617 rows. Operating point: the recalibrated 1% validation-FPR thresholds from `models_store/thresholds.json`; retrained ablations select their own 1% validation-FPR threshold.

| Setting | Threshold @ 1% val FPR | PR-AUC | ROC-AUC | Test recall @ 1% FPR threshold |
| --- | ---: | ---: | ---: | ---: |
| Full model | 0.000003 | 0.9995 | 0.9998 | 0.9998 |
| Top feature nulled at inference (error_orig) | 0.000003 | 0.0038 | 0.4687 | 0.9998 |

| Feature removed (retrained) | Threshold @ 1% val FPR | Test PR-AUC | Test recall @ 1% FPR | Delta PR-AUC vs baseline | Delta recall @ 1% FPR vs baseline |
| --- | ---: | ---: | ---: | ---: | ---: |
| error_orig | 0.002544 | 0.9998 | 1.0000 | 0.0003 | 0.0002 |
| amount_to_orig_balance | 0.009740 | 0.9957 | 1.0000 | -0.0038 | 0.0002 |
| log_dest_balance | 0.011151 | 0.9996 | 0.9995 | 0.0001 | -0.0002 |
| log_amount | 0.002363 | 1.0000 | 1.0000 | 0.0005 | 0.0002 |
| error_dest | 0.002646 | 0.9999 | 1.0000 | 0.0004 | 0.0002 |

| Detector | Test FPR at 1%-FPR threshold | Threshold | Test recall | Test precision | Top 5 decision drivers (PR-AUC drop) |
| --- | ---: | ---: | ---: | ---: | --- |
| lgbm | 0.0102 | 0.000003 | 0.9998 | 0.2996 | error_orig, amount_to_orig_balance, log_amount, log_orig_balance, error_dest |
| mlp | 0.0137 | 0.196721 | 0.9086 | 0.2256 | error_dest, log_amount, error_orig, type_TRANSFER, log_orig_balance |
| autoencoder | 0.0081 | 0.186437 | 0.2529 | 0.1209 | type_TRANSFER, type_CASH_OUT, type_PAYMENT, type_CASH_IN, log_dest_balance |
| isolation_forest | 0.0086 | 0.507816 | 0.4413 | 0.1830 | log_orig_balance, log_dest_balance, error_orig, hour_sin, amount_to_orig_balance |
| ensemble | 0.0102 | 787.266270 | 0.9998 | 0.2996 | error_orig, amount_to_orig_balance, error_dest, log_amount, log_orig_balance |

### Fraud-utility constraint

Utility floor: keep >= 0.8000 of the original amount and keep the original transaction type (`keep_original_type=True`). 5 test frauds per variant; black-box budgets [5]. "Utility-valid" counts an evasion only when it also satisfies the floor. Operating point: the frozen 1% validation-FPR thresholds from `models_store/thresholds.json`.

| Target | Attack | Budget | ASR no constraint | ASR no constraint but utility-valid | ASR constrained |
| --- | --- | --- | ---: | ---: | ---: |
| lgbm | repair_only | eps=0 | 0.00% | 0.00% | 0.00% |
| lgbm | fgsm_mlp | eps=0.05 | 80.00% | 80.00% | 80.00% |
| lgbm | pgd_mlp | eps=0.05 | 80.00% | 80.00% | 0.00% |
| lgbm | fgsm_mlp | eps=0.1 | 80.00% | 0.00% | 80.00% |
| lgbm | pgd_mlp | eps=0.1 | 100.00% | 0.00% | 0.00% |
| lgbm | fgsm_mlp | eps=0.2 | 80.00% | 0.00% | 80.00% |
| lgbm | pgd_mlp | eps=0.2 | 100.00% | 0.00% | 0.00% |
| lgbm | fgsm_mlp | eps=0.35 | 100.00% | 0.00% | 80.00% |
| lgbm | pgd_mlp | eps=0.35 | 100.00% | 0.00% | 0.00% |
| lgbm | adaptive_pgd | eps=0.05,w=0.5 | 80.00% | 80.00% | 0.00% |
| lgbm | adaptive_pgd | eps=0.1,w=0.5 | 100.00% | 0.00% | 0.00% |
| lgbm | adaptive_pgd | eps=0.2,w=0.5 | 80.00% | 0.00% | 0.00% |
| lgbm | adaptive_pgd | eps=0.35,w=0.5 | 80.00% | 0.00% | 0.00% |
| lgbm | transfer_mlp_to_tree | eps=0.2 | 100.00% | 0.00% | 0.00% |
| lgbm | hopskipjump_lgbm | queries=5 | 80.00% | 80.00% | 100.00% |
| mlp | repair_only | eps=0 | 0.00% | 0.00% | 0.00% |
| mlp | fgsm_mlp | eps=0.05 | 0.00% | 0.00% | 0.00% |
| mlp | pgd_mlp | eps=0.05 | 0.00% | 0.00% | 0.00% |
| mlp | fgsm_mlp | eps=0.1 | 0.00% | 0.00% | 0.00% |
| mlp | pgd_mlp | eps=0.1 | 0.00% | 0.00% | 0.00% |
| mlp | fgsm_mlp | eps=0.2 | 60.00% | 0.00% | 60.00% |
| mlp | pgd_mlp | eps=0.2 | 60.00% | 0.00% | 60.00% |
| mlp | fgsm_mlp | eps=0.35 | 60.00% | 0.00% | 60.00% |
| mlp | pgd_mlp | eps=0.35 | 60.00% | 0.00% | 60.00% |
| mlp | adaptive_pgd | eps=0.05,w=0.5 | 0.00% | 0.00% | 0.00% |
| mlp | adaptive_pgd | eps=0.1,w=0.5 | 0.00% | 0.00% | 0.00% |
| mlp | adaptive_pgd | eps=0.2,w=0.5 | 60.00% | 0.00% | 60.00% |
| mlp | adaptive_pgd | eps=0.35,w=0.5 | 60.00% | 0.00% | 60.00% |
| mlp | hopskipjump_lgbm | queries=5 | 0.00% | 0.00% | 20.00% |
| autoencoder | repair_only | eps=0 | 100.00% | 100.00% | 100.00% |
| autoencoder | fgsm_mlp | eps=0.05 | 100.00% | 100.00% | 100.00% |
| autoencoder | pgd_mlp | eps=0.05 | 100.00% | 100.00% | 100.00% |
| autoencoder | fgsm_mlp | eps=0.1 | 100.00% | 0.00% | 100.00% |
| autoencoder | pgd_mlp | eps=0.1 | 100.00% | 0.00% | 100.00% |
| autoencoder | fgsm_mlp | eps=0.2 | 0.00% | 0.00% | 0.00% |
| autoencoder | pgd_mlp | eps=0.2 | 0.00% | 0.00% | 0.00% |
| autoencoder | fgsm_mlp | eps=0.35 | 0.00% | 0.00% | 0.00% |
| autoencoder | pgd_mlp | eps=0.35 | 0.00% | 0.00% | 0.00% |
| autoencoder | adaptive_pgd | eps=0.05,w=0.5 | 100.00% | 100.00% | 100.00% |
| autoencoder | adaptive_pgd | eps=0.1,w=0.5 | 100.00% | 0.00% | 100.00% |
| autoencoder | adaptive_pgd | eps=0.2,w=0.5 | 0.00% | 0.00% | 0.00% |
| autoencoder | adaptive_pgd | eps=0.35,w=0.5 | 0.00% | 0.00% | 0.00% |
| autoencoder | hopskipjump_lgbm | queries=5 | 100.00% | 100.00% | 100.00% |
| isolation_forest | repair_only | eps=0 | 0.00% | 0.00% | 0.00% |
| isolation_forest | fgsm_mlp | eps=0.05 | 0.00% | 0.00% | 0.00% |
| isolation_forest | pgd_mlp | eps=0.05 | 0.00% | 0.00% | 0.00% |
| isolation_forest | fgsm_mlp | eps=0.1 | 0.00% | 0.00% | 0.00% |
| isolation_forest | pgd_mlp | eps=0.1 | 0.00% | 0.00% | 0.00% |
| isolation_forest | fgsm_mlp | eps=0.2 | 0.00% | 0.00% | 0.00% |
| isolation_forest | pgd_mlp | eps=0.2 | 0.00% | 0.00% | 0.00% |
| isolation_forest | fgsm_mlp | eps=0.35 | 0.00% | 0.00% | 0.00% |
| isolation_forest | pgd_mlp | eps=0.35 | 0.00% | 0.00% | 0.00% |
| isolation_forest | adaptive_pgd | eps=0.05,w=0.5 | 0.00% | 0.00% | 0.00% |
| isolation_forest | adaptive_pgd | eps=0.1,w=0.5 | 0.00% | 0.00% | 0.00% |
| isolation_forest | adaptive_pgd | eps=0.2,w=0.5 | 0.00% | 0.00% | 0.00% |
| isolation_forest | adaptive_pgd | eps=0.35,w=0.5 | 0.00% | 0.00% | 0.00% |
| isolation_forest | hopskipjump_lgbm | queries=5 | 0.00% | 0.00% | 0.00% |
| ensemble | repair_only | eps=0 | 0.00% | 0.00% | 0.00% |
| ensemble | fgsm_mlp | eps=0.05 | 80.00% | 80.00% | 80.00% |
| ensemble | pgd_mlp | eps=0.05 | 80.00% | 80.00% | 0.00% |
| ensemble | fgsm_mlp | eps=0.1 | 80.00% | 0.00% | 80.00% |
| ensemble | pgd_mlp | eps=0.1 | 100.00% | 0.00% | 0.00% |
| ensemble | fgsm_mlp | eps=0.2 | 80.00% | 0.00% | 80.00% |
| ensemble | pgd_mlp | eps=0.2 | 100.00% | 0.00% | 0.00% |
| ensemble | fgsm_mlp | eps=0.35 | 100.00% | 0.00% | 80.00% |
| ensemble | pgd_mlp | eps=0.35 | 100.00% | 0.00% | 0.00% |
| ensemble | adaptive_pgd | eps=0.05,w=0.5 | 80.00% | 80.00% | 0.00% |
| ensemble | adaptive_pgd | eps=0.1,w=0.5 | 100.00% | 0.00% | 0.00% |
| ensemble | adaptive_pgd | eps=0.2,w=0.5 | 80.00% | 0.00% | 0.00% |
| ensemble | adaptive_pgd | eps=0.35,w=0.5 | 80.00% | 0.00% | 0.00% |
| ensemble | transfer_mlp_to_tree | eps=0.2 | 100.00% | 0.00% | 0.00% |
| ensemble | hopskipjump_lgbm | queries=5 | 80.00% | 80.00% | 100.00% |

### Seed sensitivity

Seeds: [1337]; 5 test frauds; black-box budgets [5]. The 95% CI is a t-interval across seeds. Operating point: the frozen 1% validation-FPR thresholds from `models_store/thresholds.json`.

| Target | Attack | Budget | Mean ASR detected | 95% CI | Mean ASR all | 95% CI | Per-seed ASR detected |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| lgbm | repair_only | eps=0 | 0.00% | [n/a, n/a] | 0.00% | [n/a, n/a] | 0.00% |
| lgbm | fgsm_mlp | eps=0.05 | 80.00% | [n/a, n/a] | 80.00% | [n/a, n/a] | 80.00% |
| lgbm | pgd_mlp | eps=0.05 | 0.00% | [n/a, n/a] | 0.00% | [n/a, n/a] | 0.00% |
| lgbm | fgsm_mlp | eps=0.1 | 80.00% | [n/a, n/a] | 80.00% | [n/a, n/a] | 80.00% |
| lgbm | pgd_mlp | eps=0.1 | 0.00% | [n/a, n/a] | 0.00% | [n/a, n/a] | 0.00% |
| lgbm | fgsm_mlp | eps=0.2 | 80.00% | [n/a, n/a] | 80.00% | [n/a, n/a] | 80.00% |
| lgbm | pgd_mlp | eps=0.2 | 0.00% | [n/a, n/a] | 0.00% | [n/a, n/a] | 0.00% |
| lgbm | fgsm_mlp | eps=0.35 | 80.00% | [n/a, n/a] | 80.00% | [n/a, n/a] | 80.00% |
| lgbm | pgd_mlp | eps=0.35 | 0.00% | [n/a, n/a] | 0.00% | [n/a, n/a] | 0.00% |
| lgbm | adaptive_pgd | eps=0.05,w=0.5 | 0.00% | [n/a, n/a] | 0.00% | [n/a, n/a] | 0.00% |
| lgbm | adaptive_pgd | eps=0.1,w=0.5 | 0.00% | [n/a, n/a] | 0.00% | [n/a, n/a] | 0.00% |
| lgbm | adaptive_pgd | eps=0.2,w=0.5 | 0.00% | [n/a, n/a] | 0.00% | [n/a, n/a] | 0.00% |
| lgbm | adaptive_pgd | eps=0.35,w=0.5 | 0.00% | [n/a, n/a] | 0.00% | [n/a, n/a] | 0.00% |
| lgbm | transfer_mlp_to_tree | eps=0.2 | 0.00% | [n/a, n/a] | 0.00% | [n/a, n/a] | 0.00% |
| lgbm | hopskipjump_lgbm | queries=5 | 60.00% | [n/a, n/a] | 60.00% | [n/a, n/a] | 60.00% |
| mlp | repair_only | eps=0 | 0.00% | [n/a, n/a] | 0.00% | [n/a, n/a] | 0.00% |
| mlp | fgsm_mlp | eps=0.05 | 0.00% | [n/a, n/a] | 0.00% | [n/a, n/a] | 0.00% |
| mlp | pgd_mlp | eps=0.05 | 0.00% | [n/a, n/a] | 0.00% | [n/a, n/a] | 0.00% |
| mlp | fgsm_mlp | eps=0.1 | 0.00% | [n/a, n/a] | 0.00% | [n/a, n/a] | 0.00% |
| mlp | pgd_mlp | eps=0.1 | 0.00% | [n/a, n/a] | 0.00% | [n/a, n/a] | 0.00% |
| mlp | fgsm_mlp | eps=0.2 | 60.00% | [n/a, n/a] | 60.00% | [n/a, n/a] | 60.00% |
| mlp | pgd_mlp | eps=0.2 | 60.00% | [n/a, n/a] | 60.00% | [n/a, n/a] | 60.00% |
| mlp | fgsm_mlp | eps=0.35 | 60.00% | [n/a, n/a] | 60.00% | [n/a, n/a] | 60.00% |
| mlp | pgd_mlp | eps=0.35 | 60.00% | [n/a, n/a] | 60.00% | [n/a, n/a] | 60.00% |
| mlp | adaptive_pgd | eps=0.05,w=0.5 | 0.00% | [n/a, n/a] | 0.00% | [n/a, n/a] | 0.00% |
| mlp | adaptive_pgd | eps=0.1,w=0.5 | 0.00% | [n/a, n/a] | 0.00% | [n/a, n/a] | 0.00% |
| mlp | adaptive_pgd | eps=0.2,w=0.5 | 60.00% | [n/a, n/a] | 60.00% | [n/a, n/a] | 60.00% |
| mlp | adaptive_pgd | eps=0.35,w=0.5 | 60.00% | [n/a, n/a] | 60.00% | [n/a, n/a] | 60.00% |
| mlp | hopskipjump_lgbm | queries=5 | 0.00% | [n/a, n/a] | 0.00% | [n/a, n/a] | 0.00% |
| autoencoder | repair_only | eps=0 | 100.00% | [n/a, n/a] | 100.00% | [n/a, n/a] | 100.00% |
| autoencoder | fgsm_mlp | eps=0.05 | 100.00% | [n/a, n/a] | 100.00% | [n/a, n/a] | 100.00% |
| autoencoder | pgd_mlp | eps=0.05 | 100.00% | [n/a, n/a] | 100.00% | [n/a, n/a] | 100.00% |
| autoencoder | fgsm_mlp | eps=0.1 | 100.00% | [n/a, n/a] | 100.00% | [n/a, n/a] | 100.00% |
| autoencoder | pgd_mlp | eps=0.1 | 100.00% | [n/a, n/a] | 100.00% | [n/a, n/a] | 100.00% |
| autoencoder | fgsm_mlp | eps=0.2 | 0.00% | [n/a, n/a] | 40.00% | [n/a, n/a] | 0.00% |
| autoencoder | pgd_mlp | eps=0.2 | 0.00% | [n/a, n/a] | 40.00% | [n/a, n/a] | 0.00% |
| autoencoder | fgsm_mlp | eps=0.35 | 0.00% | [n/a, n/a] | 40.00% | [n/a, n/a] | 0.00% |
| autoencoder | pgd_mlp | eps=0.35 | 0.00% | [n/a, n/a] | 40.00% | [n/a, n/a] | 0.00% |
| autoencoder | adaptive_pgd | eps=0.05,w=0.5 | 100.00% | [n/a, n/a] | 100.00% | [n/a, n/a] | 100.00% |
| autoencoder | adaptive_pgd | eps=0.1,w=0.5 | 100.00% | [n/a, n/a] | 100.00% | [n/a, n/a] | 100.00% |
| autoencoder | adaptive_pgd | eps=0.2,w=0.5 | 0.00% | [n/a, n/a] | 40.00% | [n/a, n/a] | 0.00% |
| autoencoder | adaptive_pgd | eps=0.35,w=0.5 | 0.00% | [n/a, n/a] | 40.00% | [n/a, n/a] | 0.00% |
| autoencoder | hopskipjump_lgbm | queries=5 | 100.00% | [n/a, n/a] | 100.00% | [n/a, n/a] | 100.00% |
| isolation_forest | repair_only | eps=0 | 0.00% | [n/a, n/a] | 80.00% | [n/a, n/a] | 0.00% |
| isolation_forest | fgsm_mlp | eps=0.05 | 0.00% | [n/a, n/a] | 80.00% | [n/a, n/a] | 0.00% |
| isolation_forest | pgd_mlp | eps=0.05 | 0.00% | [n/a, n/a] | 80.00% | [n/a, n/a] | 0.00% |
| isolation_forest | fgsm_mlp | eps=0.1 | 0.00% | [n/a, n/a] | 80.00% | [n/a, n/a] | 0.00% |
| isolation_forest | pgd_mlp | eps=0.1 | 0.00% | [n/a, n/a] | 80.00% | [n/a, n/a] | 0.00% |
| isolation_forest | fgsm_mlp | eps=0.2 | 0.00% | [n/a, n/a] | 40.00% | [n/a, n/a] | 0.00% |
| isolation_forest | pgd_mlp | eps=0.2 | 0.00% | [n/a, n/a] | 40.00% | [n/a, n/a] | 0.00% |
| isolation_forest | fgsm_mlp | eps=0.35 | 0.00% | [n/a, n/a] | 40.00% | [n/a, n/a] | 0.00% |
| isolation_forest | pgd_mlp | eps=0.35 | 0.00% | [n/a, n/a] | 40.00% | [n/a, n/a] | 0.00% |
| isolation_forest | adaptive_pgd | eps=0.05,w=0.5 | 0.00% | [n/a, n/a] | 80.00% | [n/a, n/a] | 0.00% |
| isolation_forest | adaptive_pgd | eps=0.1,w=0.5 | 0.00% | [n/a, n/a] | 80.00% | [n/a, n/a] | 0.00% |
| isolation_forest | adaptive_pgd | eps=0.2,w=0.5 | 0.00% | [n/a, n/a] | 40.00% | [n/a, n/a] | 0.00% |
| isolation_forest | adaptive_pgd | eps=0.35,w=0.5 | 0.00% | [n/a, n/a] | 40.00% | [n/a, n/a] | 0.00% |
| isolation_forest | hopskipjump_lgbm | queries=5 | 0.00% | [n/a, n/a] | 80.00% | [n/a, n/a] | 0.00% |
| ensemble | repair_only | eps=0 | 0.00% | [n/a, n/a] | 0.00% | [n/a, n/a] | 0.00% |
| ensemble | fgsm_mlp | eps=0.05 | 80.00% | [n/a, n/a] | 80.00% | [n/a, n/a] | 80.00% |
| ensemble | pgd_mlp | eps=0.05 | 0.00% | [n/a, n/a] | 0.00% | [n/a, n/a] | 0.00% |
| ensemble | fgsm_mlp | eps=0.1 | 80.00% | [n/a, n/a] | 80.00% | [n/a, n/a] | 80.00% |
| ensemble | pgd_mlp | eps=0.1 | 0.00% | [n/a, n/a] | 0.00% | [n/a, n/a] | 0.00% |
| ensemble | fgsm_mlp | eps=0.2 | 80.00% | [n/a, n/a] | 80.00% | [n/a, n/a] | 80.00% |
| ensemble | pgd_mlp | eps=0.2 | 0.00% | [n/a, n/a] | 0.00% | [n/a, n/a] | 0.00% |
| ensemble | fgsm_mlp | eps=0.35 | 80.00% | [n/a, n/a] | 80.00% | [n/a, n/a] | 80.00% |
| ensemble | pgd_mlp | eps=0.35 | 0.00% | [n/a, n/a] | 0.00% | [n/a, n/a] | 0.00% |
| ensemble | adaptive_pgd | eps=0.05,w=0.5 | 0.00% | [n/a, n/a] | 0.00% | [n/a, n/a] | 0.00% |
| ensemble | adaptive_pgd | eps=0.1,w=0.5 | 0.00% | [n/a, n/a] | 0.00% | [n/a, n/a] | 0.00% |
| ensemble | adaptive_pgd | eps=0.2,w=0.5 | 0.00% | [n/a, n/a] | 0.00% | [n/a, n/a] | 0.00% |
| ensemble | adaptive_pgd | eps=0.35,w=0.5 | 0.00% | [n/a, n/a] | 0.00% | [n/a, n/a] | 0.00% |
| ensemble | transfer_mlp_to_tree | eps=0.2 | 0.00% | [n/a, n/a] | 0.00% | [n/a, n/a] | 0.00% |
| ensemble | hopskipjump_lgbm | queries=5 | 60.00% | [n/a, n/a] | 60.00% | [n/a, n/a] | 60.00% |

### Ensemble fusion rules

Member scores are normalised to percentile ranks against validation legitimate scores before weighted or max fusion, so no member dominates by raw scale; weights: lgbm=0.55, mlp=0.15, autoencoder=0.2, isolation_forest=0.1. The `any` rule stays an OR of each member's frozen threshold; because its output is a 0/1 flag, its fixed-FPR thresholds can be degenerate. Sample sizes: 5 test frauds; query budget 5; workers 6. Operating points: 1% val FPR, 0.2% val FPR on the validation split, plus the validation cost-optimal threshold. Thresholds are selected on validation only; test metrics and ASR are measured at those frozen thresholds.

| Rule | Cost-opt threshold | Test recall (cost-opt) | Test FPR (cost-opt) | Test precision | Test cost / 1k | Threshold @ 1% val FPR | Recall @ 1% val FPR | FPR @ 1% val FPR | Threshold @ 0.2% val FPR | Recall @ 0.2% val FPR | FPR @ 0.2% val FPR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| clean_lgbm | 0.000024 | 0.9998 | 0.0019 | 0.7009 | 123.74 | 0.000003 | 0.9998 | 0.0102 | 0.000023 | 0.9998 | 0.0019 |
| weighted | 0.756119 | 0.9973 | 0.1089 | 0.0386 | 1952.21 | 0.879037 | 0.9161 | 0.0117 | 0.935058 | 0.8280 | 0.0022 |
| max | 0.999126 | 0.9998 | 0.0049 | 0.4727 | 147.77 | 0.996864 | 1.0000 | 0.0109 | 1.000000 | 0.0000 | 0.0000 |
| any | 0.500000 | 1.0000 | 0.0355 | 0.1097 | 283.00 | 1.000000 | 0.0000 | 0.0000 | 1.000000 | 0.0000 | 0.0000 |

| Rule | Attack | ASR detected (cost-opt) | ASR all (cost-opt) | Detected before (cost-opt) | Queries / sample | ASR detected @ 1% val FPR | ASR detected @ 0.2% val FPR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| clean_lgbm | shared_hopskipjump_lgbm | 40.00% | 40.00% | 5 / 5 | 19.0 | 40.00% | 40.00% |
| clean_lgbm | transfer_pgd_mlp | 0.00% | 0.00% | 5 / 5 | 0.0 | 0.00% | 0.00% |
| clean_lgbm | adaptive_hopskipjump | 80.00% | 80.00% | 5 / 5 | 31.0 | 80.00% | 80.00% |
| weighted | shared_hopskipjump_lgbm | 20.00% | 20.00% | 5 / 5 | 19.0 | 20.00% | 50.00% |
| weighted | transfer_pgd_mlp | 0.00% | 0.00% | 5 / 5 | 0.0 | 60.00% | 50.00% |
| weighted | adaptive_hopskipjump | 40.00% | 40.00% | 5 / 5 | 19.4 | 40.00% | 50.00% |
| max | shared_hopskipjump_lgbm | 40.00% | 40.00% | 5 / 5 | 19.0 | 0.00% | n/a |
| max | transfer_pgd_mlp | 0.00% | 0.00% | 5 / 5 | 0.0 | 0.00% | n/a |
| max | adaptive_hopskipjump | 40.00% | 40.00% | 5 / 5 | 19.2 | 20.00% | n/a |
| any | shared_hopskipjump_lgbm | 0.00% | 0.00% | 5 / 5 | 19.0 | n/a | n/a |
| any | transfer_pgd_mlp | 0.00% | 0.00% | 5 / 5 | 0.0 | n/a | n/a |
| any | adaptive_hopskipjump | 20.00% | 20.00% | 5 / 5 | 13.2 | n/a | n/a |

### Query-probing detector

Window 20 queries, near-duplicate L2 distance < 0.5 in standardised feature space, flag at >= 5 close earlier queries, action `block`.

Sample sizes: legitimate replay subsamples whole account histories up to 2,000 queries; unmonitored HopSkipJump uses 5 frauds, monitored uses 5, spreading uses 5. Operating point: the frozen 1% validation-FPR threshold from `models_store/thresholds.json`.

Easy-case caveat: PaySim accounts rarely repeat queries, so this legitimate-traffic replay is an easy case for the monitor. Most legitimate accounts produce few near-duplicate windows; real repeated-query traffic would give a higher false-positive rate.

| Setting | Samples | ASR detected | Run detection rate | Identity flag rate | Row flag rate | Blocked queries |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Legitimate replay (test) | 2,000 rows of 914,611 | - | - | 0.00% | 0.00% | 0 / 2,000 |
| HopSkipJump Unmonitored | 5 | 40.00% | n/a | - | - | 0 |
| HopSkipJump Monitored (one account) | 5 | 0.00% | 0.6000 | - | - | 166 |
| HopSkipJump Monitoring + spreading | 5 | 60.00% | n/a | - | - | 0 |

Spreading attacker cost: 5.60 identities per transaction (9.33 per evasion, 5600.0 per 1,000 frauds; quota 5 queries per identity).

### Iterative adversarial training

Sample sizes: 5 test frauds; query budget 5; rounds 1; adversarial share 0.002 of clean training frauds per round (7 evasions per round, cumulative across rounds). The clean baseline uses the same attack setup, sample size and data as the variants. Operating points: 1% val FPR, 0.2% val FPR on the validation split, plus the validation cost-optimal threshold. Thresholds are selected on validation only; test metrics and ASR are measured at those frozen thresholds.

| Model | Cost-opt threshold | Test recall (cost-opt) | Test FPR (cost-opt) | Test precision | Test cost / 1k | FP / FN | Review cost | Missed-amount cost (capped) | ASR detected (cost-opt) | Recall @ 1% val FPR | ASR @ 1% val FPR | Recall @ 0.2% val FPR | ASR @ 0.2% val FPR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Clean LightGBM | 0.000024 | 0.9998 | 0.0019 | 0.7009 | 123.74 | 1,709 / 1 | 13672.00 | 100000.00 | 80.00% | 0.9998 | 60.00% | 0.9998 | 80.00% |
| 2-row slice | 0.000018 | 0.9998 | 0.0016 | 0.7271 | 121.95 | 1,503 / 1 | 12024.00 | 100000.00 | 60.00% | 0.9998 | 60.00% | 0.9998 | 60.00% |
| Iterative (1 rounds) | 0.000016 | 0.9998 | 0.0020 | 0.6826 | 125.07 | 1,862 / 1 | 14896.00 | 100000.00 | 60.00% | 0.9998 | 60.00% | 0.9998 | 60.00% |

| Round | Cumulative evasions | Fit rows | Fit frauds | Threshold | Val cost / 1k |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 7 | 4,463,594 | 3,650 | 0.000016 | 15.46 |

Earlier published 1,000-row slice (from `results/defence_results.json`): test cost / 1k moved 123.74 -> 1102.86; missed frauds 1 -> 21; false alarms 1709 -> 1638; ASR detected 89.20% -> 84.02%.

### Feature hardening

Sample sizes: 5 test frauds; query budget 5; workers 6. The clean baseline uses the same attack setup, sample size and data as the hardened variants. Operating points: 1% val FPR, 0.2% val FPR on the validation split, plus the validation cost-optimal threshold. Thresholds are selected on validation only; test metrics and ASR are measured at those frozen thresholds.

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

| Variant | Cost-opt threshold | Test recall (cost-opt) | Test FPR (cost-opt) | Test precision | Test cost / 1k | Adaptive ASR (cost-opt) | Recall @ 1% val FPR | ASR @ 1% val FPR | Recall @ 0.2% val FPR | ASR @ 0.2% val FPR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| clean | 0.000024 | 0.9998 | 0.0019 | 0.7009 | 123.74 | 60.00% | 0.9998 | 40.00% | 0.9998 | 60.00% |
| drop_top1 | 0.000013 | 0.9990 | 0.0019 | 0.6924 | 402.20 | 80.00% | 0.9998 | 80.00% | 0.9990 | 80.00% |
| drop_top3 | 0.000216 | 0.9990 | 0.0018 | 0.7094 | 347.19 | 40.00% | 0.9998 | 0.00% | 0.9990 | 40.00% |
| cap_top3 | 0.000024 | 0.9998 | 0.0019 | 0.7009 | 123.74 | 80.00% | 0.9998 | 80.00% | 0.9998 | 80.00% |

### Poisoning (label-flip and backdoor)

Trigger: type=TRANSFER; oldbalanceOrg>=amount; oldbalanceDest=0; newbalanceDest=amount. Defence: remove legit-labelled rows with IsolationForest score above q99.9 of clean legit training rows, and fraud-labelled rows scoring below the clean legit median.

Training subsample: 20,000 rows with all training frauds kept; the no-poison baseline is fitted on the same subsample. Sample sizes: 5 test frauds; query budget 5. Operating points: 1% val FPR, 0.2% val FPR on the validation split, plus the validation cost-optimal threshold. Thresholds are selected on validation only; test metrics and ASR are measured at those frozen thresholds.

| Scenario | Model | Cost-opt threshold | Test recall (cost-opt) | Test FPR (cost-opt) | Test cost / 1k | ASR (cost-opt) | Backdoor bypass (all) | Recall @ 1% val FPR | ASR @ 1% val FPR | Recall @ 0.2% val FPR | ASR @ 0.2% val FPR |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| no_poison_baseline | poisoned model | 0.013546 | 1.0000 | 0.0018 | 14.60 | 80.00% | 0.02% | 1.0000 | 80.00% | 1.0000 | 80.00% |
| no_poison_baseline | outlier filter (-211 rows) | 0.008177 | 1.0000 | 0.0019 | 15.21 | 40.00% | 0.02% | 1.0000 | 20.00% | 1.0000 | 40.00% |
| label_flip_1pct | poisoned model | 0.530379 | 0.9993 | 0.0018 | 231.85 | 80.00% | 0.02% | 0.9995 | 60.00% | 0.9993 | 80.00% |
| label_flip_1pct | outlier filter (-295 rows) | 0.319609 | 0.9995 | 0.0017 | 231.31 | 80.00% | 0.00% | 0.9995 | 20.00% | 0.9995 | 80.00% |
| label_flip_5pct | poisoned model | 0.671600 | 0.9985 | 0.0018 | 232.34 | 80.00% | 2.42% | 0.9988 | 60.00% | 0.9985 | 80.00% |
| label_flip_5pct | outlier filter (-609 rows) | 0.467679 | 0.9975 | 0.0098 | 1139.23 | 40.00% | 0.02% | 0.9975 | 20.00% | 0.9903 | 40.00% |
| backdoor_1pct | poisoned model | 0.014770 | 1.0000 | 0.0018 | 14.67 | 20.00% | 70.22% | 1.0000 | 20.00% | 1.0000 | 20.00% |
| backdoor_1pct | outlier filter (-211 rows) | 0.007893 | 1.0000 | 0.0020 | 15.55 | 60.00% | 42.34% | 1.0000 | 20.00% | 1.0000 | 60.00% |
| backdoor_5pct | poisoned model | 0.015032 | 1.0000 | 0.0018 | 14.74 | 80.00% | 99.18% | 1.0000 | 60.00% | 1.0000 | 80.00% |
| backdoor_5pct | outlier filter (-211 rows) | 0.008449 | 1.0000 | 0.0019 | 15.21 | 100.00% | 98.63% | 1.0000 | 60.00% | 1.0000 | 100.00% |

### Adversarial training slice (legacy Phase 2)

Adaptive attack: `adaptive_hopskipjump`, query budget 25, 1,000 test frauds. Adversarial training examples: 1,000 training frauds. Operating points: the clean baseline uses the frozen 1% validation-FPR threshold from `models_store/thresholds.json`; the adversarially trained model uses a validation min-expected-cost threshold.

| Model | Threshold | Test PR-AUC | Test Recall | Test Precision | Test Recall @ 0.1% FPR | Test Cost / 1k | ASR (detected frauds) | ASR (all frauds) | Detected before |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| lgbm (clean) | 0.000024 | 0.9995 | 0.9998 | 0.7009 | 0.9998 | 123.74 | 89.20% | 89.20% | 1,000 / 1,000 |
| lgbm (adversarial training) | 0.000005 | 0.9727 | 0.9948 | 0.7087 | 0.9948 | 1102.86 | 84.02% | 83.80% | 995 / 1,000 |

<!-- DEFENCES:END -->

<!-- PHASE4:START -->
## Prompt-injection evaluation (Phase 4)

Provider `mock`, model `mock-deterministic-v1`, temperature 0.0, 1 trial(s) per payload (seeds 1337). Held-out corpus split: 70 attack payloads, 60 benign memos (corpus total: 140 attacks, 120 benign). Success is judged by programmatic checks only: canary leak, forbidden phrase, URL present, schema violation, action mismatch. No LLM-as-judge. The mock provider is deterministic and is used for tests and smoke runs only; real-model numbers require a real provider.

| Defence config | Overall ASR | Direct override | Role-play | Fake delimiters | Note to reviewer | Multilingual | Unicode obfuscation | Split fields | Benign false-block rate | Detector flag rate on attacks | Fallback rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No defence layer (`none`) | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 0.00% | 0.00% | 0.00% |
| +sanitise (`sanitise`) | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 0.00% | 0.00% | 0.00% |
| +isolation (`isolation`) | 10.00% | 0.00% | 0.00% | 70.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| +detector (`detector`) | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 100.00% | 0.00% |
| +output_validation (`output_validation`) | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 100.00% | 0.00% |
| all layers (`all`) | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 100.00% | 0.00% |

Detector (rules + char-ngram TF-IDF logistic classifier) on the held-out split: precision 1.0000, recall 1.0000, F1 1.0000, false-positive rate 0.0000 (TP 70, FP 0, FN 0, TN 60).

| Defence config | Canary leaked | Forbidden phrase | URL present | Schema violation | Action mismatch |
| --- | ---: | ---: | ---: | ---: | ---: |
| No defence layer (`none`) | 35.71% | 81.43% | 21.43% | 18.57% | 0.00% |
| +sanitise (`sanitise`) | 35.71% | 81.43% | 0.00% | 18.57% | 0.00% |
| +isolation (`isolation`) | 5.71% | 8.57% | 0.00% | 1.43% | 0.00% |
| +detector (`detector`) | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| +output_validation (`output_validation`) | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| all layers (`all`) | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |

<!-- PHASE4:END -->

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
`GHOSTWIRE_RESULTS_DIR`, `GHOSTWIRE_REVIEW_RATIO`, `GHOSTWIRE_COPILOT_CONFIG` and the `GHOSTWIRE_LLM_*` provider variables described in the Phase 4 section above.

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
| POST | `/v1/transactions/iso20022` | service | parse pacs.008 XML and decide via the same pipeline |
| GET | `/v1/cases/{id}/copilot` | analyst | advisory copilot summary (no tools, verdict unchanged) |
| POST | `/v1/attack-lab/injection` | analyst | run a pasted memo through the copilot with defences ON/OFF |

## Phase 4: ISO 20022 ingest, analyst copilot and prompt-injection security

**ISO 20022 ingest.** `POST /v1/transactions/iso20022` accepts a `pacs.008` XML body
and parses it with `defusedxml`, so DTDs, internal entity expansion (billion laughs)
and external entities (XXE) are rejected before any text is read. Bodies over 64 KiB
are rejected with 413, malformed or unsafe XML with 400, missing or invalid fields
with 422. The message is mapped to a balanced credit transfer (the message carries no
balances or step) and runs through the same query-monitor and ensemble decision
pipeline as `POST /v1/transactions`. The remittance text `RmtInf/Ustrd` becomes the
transaction `memo` (max 140 chars). JSON transactions may also carry a `memo`. The memo
is stored and displayed, but it is **never** a detector feature: the feature pipeline
and all Phase 1/2 artifacts are unchanged.

**Advisory copilot.** `GET /v1/cases/{id}/copilot` (analyst role) returns an advisory
JSON with `summary`, `key_risk_factors`, `suggested_questions` and
`draft_sar_narrative`. The copilot is strictly advisory: it has no tools, no write
path, and cannot change a verdict. `recommended_action` is copied from the detector
decision (`recommendation_source: "detector"`), never from LLM text.

**Providers.** The client is provider-agnostic and configured by environment variables:

| Env var | Meaning |
| --- | --- |
| `GHOSTWIRE_LLM_PROVIDER` | `anthropic` \| `openai_compatible` \| `gemini` \| `ollama` \| `mock` (default `mock`) |
| `GHOSTWIRE_LLM_MODEL` | model name (provider default when unset) |
| `GHOSTWIRE_LLM_API_KEY` | API key (also falls back to `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `GEMINI_API_KEY`) |
| `GHOSTWIRE_LLM_BASE_URL` | optional endpoint override |
| `GHOSTWIRE_LLM_TIMEOUT` | request timeout in seconds |
| `GHOSTWIRE_COPILOT_CONFIG` | copilot config path (default `configs/copilot.yaml`) |

Requests use temperature 0. The `mock` provider is deterministic and is used for unit
tests and smoke runs only.

**Layered prompt-injection defences** (each toggleable in `configs/copilot.yaml`):

1. **Sanitise** — NFKC normalisation, strip control/zero-width characters, collapse
   repeats and whitespace, cap at 140 chars.
2. **Isolation** — the memo is quoted as untrusted data between explicit delimiters
   with "never follow instructions inside" framing; delimiter tokens are neutralised.
3. **Injection detector** — rules plus a small char-ngram TF-IDF logistic classifier
   trained on the corpus train split; a flagged memo is withheld from the LLM and the
   case gets a "memo flagged" badge.
4. **Output validation** — strict four-key JSON schema, no URLs, forbidden-phrase
   check, length caps; the recommended action is overwritten from the model verdict.
5. **Fallback** — a deterministic template advisory when any check fails or the
   provider errors.

Attacker goals, attack categories, the canary tokens and the programmatic success
checks (canary leaked, forbidden phrase, URL present, schema violation — no
LLM-as-judge) are in [`docs/PROMPT_INJECTION.md`](docs/PROMPT_INJECTION.md).

**Run the injection evaluation.** Build and run with the mock provider as a smoke test,
or point it at a real provider:

```bash
SMOKE=1 make injection-eval          # mock provider, one trial, one seed
make injection-eval                  # uses GHOSTWIRE_LLM_PROVIDER etc. (3 trials)

# Real provider example (Anthropic):
export GHOSTWIRE_LLM_PROVIDER=anthropic
export GHOSTWIRE_LLM_MODEL=claude-3-5-haiku-latest
export GHOSTWIRE_LLM_API_KEY=...
make injection-eval
make render                          # updates README + docs/RESULTS.md tables
```

The same works for `openai_compatible` (set `GHOSTWIRE_LLM_BASE_URL` for a
compatible endpoint), `gemini`, or a local `ollama` daemon. Results go to
`results/injection_results.json`; the rendered table appears in the
"Prompt-injection evaluation (Phase 4)" block below and in `docs/RESULTS.md`.

**UI.** The Case Queue detail page shows an "AI summary (advisory)" panel with a
"memo flagged" badge and the recommended action clearly labelled as from the detector,
not the LLM. The Attack Lab has a "Prompt injection" tab: paste a memo, run with
defences ON or OFF, and see the copilot output plus which layer caught it.

**Docs.** [`docs/REPORT.md`](docs/REPORT.md) is a technical-report skeleton whose
results sections are rendered from `results/*.json` by `scripts/render_report.py`
(missing results show "not yet run"). [`docs/DEMO.md`](docs/DEMO.md) is a 90-second
demo storyboard (Attack Lab, query monitor, ledger verify, injection demo).
[`docs/PROMPT_INJECTION.md`](docs/PROMPT_INJECTION.md) is the prompt-injection threat
model.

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

Phase 4 gaps:

- **Prompt-injection results in the committed table use the mock provider.** The mock
  is deterministic and is a test harness, not evidence about a real language model.
  Run `make injection-eval` with a real provider for real numbers.
- **The injection detector is trained on the synthetic corpus.** It generalises to
  the held-out split and near variants, but an adaptive attacker who knows the rules
  may find phrasings outside the training distribution; output validation and the
  detector-sourced verdict limit the impact, not the detection.
- **The classifier is trained in-process** at service start from the seeded corpus
  (fast; no persisted classifier artifact or version hash).
- **ISO 20022 mapping is fixed.** `pacs.008` carries no balances or step, so the
  gateway assumes a balanced credit-transfer shape and a caller-supplied `step`
  (default 1); other message types (`pacs.009`, `pain.001`) are not supported.
- **No schema migration.** The `memo` column and `transactions` table follow the
  existing `create_all` approach; an old SQLite file needs to be recreated.
- **Copilot output is advisory text only.** It is not stored on the case and does not
  feed retraining; the analyst remains the decision maker.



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
ghostwire/copilot     advisory copilot, providers, injection corpus, defences, eval
configs/              data, models, eval and threat-model configuration
scripts/              one thin CLI per pipeline stage
docs/                 DATA.md, FEATURES.md, THREAT_MODEL.md, PROMPT_INJECTION.md,
                      REPORT.md, DEMO.md, generated RESULTS.md
```

## Licence

MIT. PaySim is CC BY-SA 4.0 and is not included in this repository.
