## Validity audit: leakage and decision drivers

Feature importance is LightGBM gain on the trained model. Ablations retrain the same configuration with one top-5 feature removed.

Sample sizes: train 20,000 rows (max_train_rows=20,000), test 918,617 rows. Operating point: the recalibrated 1% validation-FPR thresholds from `models_store/thresholds.json`; retrained ablations select their own 1% validation-FPR threshold.

| Setting | Threshold @ 1% val FPR | PR-AUC | ROC-AUC | Test recall @ 1% FPR threshold |
| --- | ---: | ---: | ---: | ---: |
| Full model | 0.000003 | 0.9995 | 0.9998 | 0.9998 |
| Top feature nulled at inference (error_orig) | 0.000003 | 0.0038 | 0.4687 | 0.9998 |

| Feature removed (retrained) | Threshold @ 1% val FPR | Test PR-AUC | Test recall @ 1% FPR | Delta PR-AUC vs baseline | Delta recall @ 1% FPR vs baseline |
| --- | ---: | ---: | ---: | ---: | ---: |
| error_orig | 0.002544 | 0.9998 | 1.0000 | 0.0003 | 0.0002 |
| amount_to_orig_balance | 0.009740 | 0.9957 | 1.0000 | -0.0038 | 0.0002 |
| log_dest_balance | 0.011151 | 0.9996 | 0.9995 | 0.0001 | -0.0002 |
| log_amount | 0.002363 | 1.0000 | 1.0000 | 0.0005 | 0.0002 |
| error_dest | 0.002646 | 0.9999 | 1.0000 | 0.0004 | 0.0002 |

| Detector | Test FPR at 1%-FPR threshold | Threshold | Test recall | Test precision | Top 5 decision drivers (PR-AUC drop) |
| --- | ---: | ---: | ---: | ---: | --- |
| lgbm | 0.0102 | 0.000003 | 0.9998 | 0.2996 | error_orig, amount_to_orig_balance, log_amount, log_orig_balance, error_dest |
| mlp | 0.0137 | 0.196721 | 0.9086 | 0.2256 | error_dest, log_amount, error_orig, type_TRANSFER, log_orig_balance |
| autoencoder | 0.0081 | 0.186437 | 0.2529 | 0.1209 | type_TRANSFER, type_CASH_OUT, type_PAYMENT, type_CASH_IN, log_dest_balance |
| isolation_forest | 0.0086 | 0.507816 | 0.4413 | 0.1830 | log_orig_balance, log_dest_balance, error_orig, hour_sin, amount_to_orig_balance |
| ensemble | 0.0102 | 787.266270 | 0.9998 | 0.2996 | error_orig, amount_to_orig_balance, error_dest, log_amount, log_orig_balance |
