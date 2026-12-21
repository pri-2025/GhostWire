## Phase 2 slice: adversarial training of LightGBM

Adaptive attack: `adaptive_hopskipjump`, query budget 25, 1,000 test frauds. Adversarial training examples: 1,000 training frauds. Operating points: the clean baseline uses the frozen 1% validation-FPR threshold from `models_store/thresholds.json`; the adversarially trained model uses a validation min-expected-cost threshold.

| Model | Threshold | Test PR-AUC | Test Recall | Test Precision | Test Recall @ 0.1% FPR | Test Cost / 1k | ASR (detected frauds) | ASR (all frauds) | Detected before |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| lgbm (clean) | 0.000024 | 0.9995 | 0.9998 | 0.7009 | 0.9998 | 123.74 | 89.20% | 89.20% | 1,000 / 1,000 |
| lgbm (adversarial training) | 0.000005 | 0.9727 | 0.9948 | 0.7087 | 0.9948 | 1102.86 | 84.02% | 83.80% | 995 / 1,000 |
