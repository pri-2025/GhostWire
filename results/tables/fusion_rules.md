## Ensemble fusion rules

| Rule | Threshold | Test PR-AUC | Test recall | Test FPR | Test precision | Test cost / 1k |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| weighted | 5519.104299 | 0.9995 | 0.9998 | 0.0019 | 0.7009 | 123.74 |
| max | 10033.874263 | 0.9995 | 0.9998 | 0.0019 | 0.7009 | 123.74 |
| any | 0.500000 | 0.1097 | 1.0000 | 0.0355 | 0.1097 | 283.00 |

| Rule | Attack | ASR detected | ASR all | Detected before | Queries / sample |
| --- | --- | ---: | ---: | ---: | ---: |
| weighted | shared_hopskipjump_lgbm | 65.50% | 65.50% | 200 / 200 | 75.3 |
| weighted | transfer_pgd_mlp | 3.50% | 3.50% | 200 / 200 | 0.0 |
| weighted | adaptive_hopskipjump | 73.50% | 73.50% | 200 / 200 | 83.9 |
| max | shared_hopskipjump_lgbm | 65.50% | 65.50% | 200 / 200 | 75.3 |
| max | transfer_pgd_mlp | 3.50% | 3.50% | 200 / 200 | 0.0 |
| max | adaptive_hopskipjump | 71.50% | 71.50% | 200 / 200 | 81.2 |
| any | shared_hopskipjump_lgbm | 5.50% | 5.50% | 200 / 200 | 75.3 |
| any | transfer_pgd_mlp | 0.00% | 0.00% | 200 / 200 | 0.0 |
| any | adaptive_hopskipjump | 11.50% | 11.50% | 200 / 200 | 21.0 |
