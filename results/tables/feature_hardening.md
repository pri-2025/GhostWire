## Feature hardening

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
