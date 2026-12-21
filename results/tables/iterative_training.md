## Iterative adversarial training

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
