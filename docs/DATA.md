# Data

## Source

[PaySim](https://www.kaggle.com/datasets/ealaxi/paysim1) — a synthetic mobile-money
transaction log generated from a real African mobile-money provider's aggregated
statistics. It is the standard public benchmark for transaction fraud detection.

| Property | Value |
| --- | --- |
| Rows | 6,362,620 |
| Time range | `step` 1–743, one step = one hour |
| Fraud rate | ~0.13% |
| Size on disk | ~470 MB compressed |
| Licence | CC BY-SA 4.0 (see the Kaggle page) |

PaySim is *synthetic*. That is a real limitation: its fraud pattern is a small,
generator-specific rule family, so absolute detection quality is more optimistic
than on real payment data. Everything here — the split, the feature code, the
attack code, the metric code — is dataset-agnostic and runs unchanged on a real
transaction log with the same schema.

## Credentials

The Kaggle API needs a token.

1. Sign in to Kaggle → **Account** → **Create New Token**. This downloads
   `kaggle.json`.
2. Put it in one of these locations (the script checks both):

   ```
   ~/.kaggle/kaggle.json                     # POSIX and Windows (USERPROFILE)
   ~/.config/kaggle/kaggle.json              # XDG
   ```

   On Windows that is `C:\Users\<you>\.kaggle\kaggle.json`.

3. Or export the credentials instead:

   ```bash
   export KAGGLE_USERNAME=your_username
   export KAGGLE_KEY=your_api_key
   ```

`kaggle.json` is gitignored. Never commit it.

## Download

```bash
make data
```

This downloads the archive into `data/raw/_download`, extracts the CSV to
`data/raw/paysim.csv`, and writes `data/raw/SOURCE.txt` with size and sha256. The
step is explicit and manual on purpose: ~470 MB, and it consumes a Kaggle API call.

Verify without downloading:

```bash
python scripts/download_data.py --verify-only --strict-rows
```

## Splits

The split is **time-ordered on `step`**; nothing is shuffled:

| Split | Rows | Rule |
| --- | --- | --- |
| train | ~70% | earliest steps |
| val | ~15% | next block |
| test | ~15% | latest steps |

Cut points are the row quantiles of the `step` column
(`configs/data.yaml: split.train_fraction / val_fraction`), rounded down to whole
steps. Row quantiles are used rather than step quantiles because transaction
volume is not uniform over time. `ghostwire/data/load.py::_assert_time_ordered`
guarantees that every training row precedes every validation row, and every
validation row precedes every test row; a violation raises.

Threshold selection happens on validation only and is frozen before the test split
is scored (`threshold_fit_split: "val"` in `results/baseline_metrics.json`).

## Leakage controls

| Risk | Control |
| --- | --- |
| `isFlaggedFraud` encodes the label (a legacy rule: amount > 200k on TRANSFER) | dropped at load; asserted absent from every feature |
| `isFraud` reaching a detector | only `ghostwire/data`, `ghostwire/eval` and `ghostwire/attacks` read it; a test scans the detection modules for label identifiers |
| Account IDs as features | `nameOrig`/`nameDest` are only used to group history; never model inputs |
| Future information in velocity features | every history aggregate uses strictly earlier `step`; ties at the same step are excluded; tested |
| Test-set tuning | thresholds fit on validation only, then frozen |

## Synthetic fixture (tests only)

`ghostwire/data/synthetic.py` generates a small PaySim-shaped frame for unit tests
and CI. It has the same columns, balance bookkeeping, same-step ties and a fraud
rate of roughly 1%. It exists so `pytest` runs in seconds without the 470 MB CSV.

**Numbers from it are never reported.** `--synthetic` runs write to
`.synthetic_run/`, and every results file records `"synthetic": true`.
