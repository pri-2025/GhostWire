## Feature hardening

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
