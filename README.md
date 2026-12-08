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

**Phase 1 in progress** — data → features → models → evaluation → attacks → API → tests.
Gateway integration, a mutable ledger and defences are later phases and are not built yet.

The detection pipeline, attack suite and API are implemented and unit-tested. The
real-data run has not been executed yet because the PaySim download needs Kaggle
credentials; see [Getting the data](#getting-the-data). The results block below is
generated only after `make eval` and `make attack` have run.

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
from the MLP to the tree ensemble. `repair_only` (ε = 0) is reported separately because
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
```

`make data train eval attack` runs end-to-end from a clean clone once credentials are
present. `make ci-synthetic` runs the same pipeline on the CI fixture; it writes to
`.synthetic_run/` and its numbers are never reported.

### Getting the data

PaySim is downloaded from Kaggle and is not redistributed here. Create a token at
<https://www.kaggle.com/settings/api>, save it as `~/.kaggle/kaggle.json` (on Windows:
`C:\Users\<you>\.kaggle\kaggle.json`), or export `KAGGLE_USERNAME` and `KAGGLE_KEY`.
See [`docs/DATA.md`](docs/DATA.md). `make data` then extracts
`data/raw/paysim.csv` and records its size and sha256 in `data/raw/SOURCE.txt`.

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
| lgbm | hopskipjump_lgbm | queries=25 | 107 | 76.00% | 76.00% | 150 / 150 |
| lgbm | hopskipjump_lgbm | queries=50 | 369 | 76.00% | 76.00% | 150 / 150 |
| lgbm | hopskipjump_lgbm | queries=100 | 1,420 | 76.67% | 76.67% | 150 / 150 |
| lgbm | transfer_mlp_to_tree | eps=0.2 | — | 0.17% | 0.17% | 4,005 / 4,006 |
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
| autoencoder | hopskipjump_lgbm | queries=25 | 107 | 0.69% | 4.00% | 145 / 150 |
| autoencoder | hopskipjump_lgbm | queries=50 | 369 | 0.00% | 3.33% | 145 / 150 |
| autoencoder | hopskipjump_lgbm | queries=100 | 1,420 | 0.69% | 4.00% | 145 / 150 |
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
| isolation_forest | hopskipjump_lgbm | queries=25 | 107 | 0.00% | 1.33% | 148 / 150 |
| isolation_forest | hopskipjump_lgbm | queries=50 | 369 | 0.00% | 1.33% | 148 / 150 |
| isolation_forest | hopskipjump_lgbm | queries=100 | 1,420 | 0.00% | 1.33% | 148 / 150 |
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
| ensemble | hopskipjump_lgbm | queries=25 | 107 | 76.00% | 76.00% | 150 / 150 |
| ensemble | hopskipjump_lgbm | queries=50 | 369 | 76.00% | 76.00% | 150 / 150 |
| ensemble | hopskipjump_lgbm | queries=100 | 1,420 | 76.67% | 76.67% | 150 / 150 |
| ensemble | transfer_mlp_to_tree | eps=0.2 | — | 0.17% | 0.17% | 4,005 / 4,006 |

ASR (detected frauds) counts only frauds the detector caught before the
attack, which is the honest denominator for evasion.
<!-- RESULTS:END -->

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
- **Black-box samples are capped** by `--blackbox-samples` for runtime; the cap and the
  exact count are recorded in `attack_results.json`.
- **HopSkipJump's query budget is nominal.** ART's `max_eval` is a per-iteration budget,
  so a run labelled `queries=100` actually spent ~1,400 queries per sample. The measured
  number is reported next to every point; ASR is plotted against the label, not the spend.
- **No defences yet.** Adversarial training, input sanitisation and detector diversity
  are Phase 2.

## Layout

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
