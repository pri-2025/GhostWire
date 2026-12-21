## Poisoning (label-flip and backdoor)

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
