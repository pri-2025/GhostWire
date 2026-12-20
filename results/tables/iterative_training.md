## Iterative adversarial training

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
