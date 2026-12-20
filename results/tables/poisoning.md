## Poisoning (label-flip and backdoor)

Trigger: type=TRANSFER; oldbalanceOrg>=amount; oldbalanceDest=0; newbalanceDest=amount. Defence: remove legit-labelled rows with IsolationForest score above q99.9 of clean legit training rows, and fraud-labelled rows scoring below the clean legit median.

| Scenario | Clean recall | Clean precision | Clean FPR | Clean cost / 1k | Adaptive ASR | Backdoor bypass (all) | Rows removed | Filtered recall | Filtered cost / 1k | Filtered ASR | Filtered backdoor bypass |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| label_flip_1pct | 0.9998 | 0.6763 | 0.0021 | 125.55 | 64.00% | 0.02% | 3,146 | 0.9983 | 453.95 | 78.00% | 1.20% |
| label_flip_5pct | 0.9993 | 0.6965 | 0.0019 | 124.05 | 46.50% | 0.17% | 13,076 | 0.9978 | 128.52 | 51.50% | 0.15% |
| backdoor_1pct | 1.0000 | 0.7103 | 0.0018 | 14.23 | 61.00% | 0.02% | 698 | 1.0000 | 17.17 | 63.50% | 0.02% |
| backdoor_5pct | 1.0000 | 0.7084 | 0.0018 | 14.36 | 75.00% | 2.05% | 699 | 1.0000 | 17.30 | 62.00% | 0.02% |
