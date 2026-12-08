## Frozen thresholds and cost

| Detector | Threshold | Val cost / 1k | Test cost / 1k | Val PR-AUC | Test PR-AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| lgbm | 0.000024 | 15.45 | 123.74 | 0.9911 | 0.9995 |
| mlp | 0.122934 | 876.58 | 4837.11 | 0.6754 | 0.8242 |
| autoencoder | 0.002360 | 5388.91 | 15202.65 | 0.0124 | 0.1096 |
| isolation_forest | 0.038497 | 6652.03 | 9052.23 | 0.0139 | 0.1168 |
| ensemble | 5519.104299 | 15.45 | 123.74 | 0.9945 | 0.9995 |
