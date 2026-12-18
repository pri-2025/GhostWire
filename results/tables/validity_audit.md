## Validity audit: leakage and decision drivers

Feature importance is LightGBM gain on the trained model. Ablations retrain the same configuration with one top-5 feature removed.

| Setting | PR-AUC | ROC-AUC | Recall @ 1% FPR |
| --- | ---: | ---: | ---: |
| Full model | 0.9995 | 0.9998 | 0.9998 |
| Top feature nulled at inference (error_orig) | 0.0038 | 0.4687 | 0.0000 |

| Feature removed (retrained) | Test PR-AUC | Test recall @ 1% FPR | Delta PR-AUC vs baseline | Delta recall @ 1% FPR vs baseline |
| --- | ---: | ---: | ---: | ---: |
| error_orig | 0.9786 | 0.9998 | -0.0209 | 0.0000 |
| amount_to_orig_balance | 0.7646 | 0.9566 | -0.2349 | -0.0432 |
| log_dest_balance | 0.9872 | 0.9995 | -0.0123 | -0.0002 |
| log_amount | 0.9720 | 0.9958 | -0.0275 | -0.0040 |
| error_dest | 0.9982 | 0.9985 | -0.0013 | -0.0012 |

| Detector | FPR at frozen threshold | Threshold | Test recall | Test precision | Top 5 decision drivers (PR-AUC drop) |
| --- | ---: | ---: | ---: | ---: | --- |
| lgbm | 0.0019 | 0.000024 | 0.9998 | 0.7009 | error_orig, amount_to_orig_balance, log_amount, log_orig_balance, error_dest |
| mlp | 0.0669 | 0.122934 | 0.9818 | 0.0604 | error_dest, log_amount, error_orig, type_TRANSFER, log_orig_balance |
| autoencoder | 0.5484 | 0.002360 | 0.9688 | 0.0077 | type_TRANSFER, type_CASH_OUT, type_PAYMENT, type_CASH_IN, log_dest_balance |
| isolation_forest | 0.8418 | 0.038497 | 0.9938 | 0.0051 | log_orig_balance, log_dest_balance, error_orig, hour_sin, amount_to_orig_balance |
| ensemble | 0.0019 | 5519.104299 | 0.9998 | 0.7009 | error_orig, amount_to_orig_balance, error_dest, log_amount, log_orig_balance |
