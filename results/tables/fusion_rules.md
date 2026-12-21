## Ensemble fusion rules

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
