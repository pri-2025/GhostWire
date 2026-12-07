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
Not generated yet. Run `make eval` and `make attack`, then `make render`; this block is
replaced with tables read from `results/baseline_metrics.json` and
`results/attack_results.json`.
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
- **Black-box samples are capped** (default 300 frauds) for runtime; the cap and the
  exact count are recorded in `attack_results.json`.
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
