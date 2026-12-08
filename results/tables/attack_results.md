## Attack success rate (fraction of frauds pushed below the frozen threshold)

| Target | Attack | Budget | Queries / sample | ASR (detected frauds) | ASR (all frauds) | Detected before |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| lgbm | repair_only | eps=0 | — | 0.02% | 0.02% | 4,005 / 4,006 |
| lgbm | fgsm_mlp | eps=0.05 | — | 1.20% | 1.20% | 4,005 / 4,006 |
| lgbm | fgsm_mlp | eps=0.1 | — | 1.30% | 1.30% | 4,005 / 4,006 |
| lgbm | fgsm_mlp | eps=0.2 | — | 1.17% | 1.17% | 4,005 / 4,006 |
| lgbm | fgsm_mlp | eps=0.35 | — | 1.45% | 1.45% | 4,005 / 4,006 |
| lgbm | pgd_mlp | eps=0.05 | — | 0.02% | 0.02% | 4,005 / 4,006 |
| lgbm | pgd_mlp | eps=0.1 | — | 0.02% | 0.02% | 4,005 / 4,006 |
| lgbm | pgd_mlp | eps=0.2 | — | 0.17% | 0.17% | 4,005 / 4,006 |
| lgbm | pgd_mlp | eps=0.35 | — | 0.17% | 0.17% | 4,005 / 4,006 |
| lgbm | adaptive_pgd | eps=0.05,w=0.5 | — | 0.02% | 0.02% | 4,005 / 4,006 |
| lgbm | adaptive_pgd | eps=0.1,w=0.5 | — | 0.05% | 0.05% | 4,005 / 4,006 |
| lgbm | adaptive_pgd | eps=0.2,w=0.5 | — | 0.07% | 0.07% | 4,005 / 4,006 |
| lgbm | adaptive_pgd | eps=0.35,w=0.5 | — | 0.07% | 0.07% | 4,005 / 4,006 |
| lgbm | hopskipjump_lgbm | queries=25 | 107 | 76.00% | 76.00% | 150 / 150 |
| lgbm | hopskipjump_lgbm | queries=50 | 369 | 76.00% | 76.00% | 150 / 150 |
| lgbm | hopskipjump_lgbm | queries=100 | 1,420 | 76.67% | 76.67% | 150 / 150 |
| lgbm | transfer_mlp_to_tree | eps=0.2 | — | 0.17% | 0.17% | 4,005 / 4,006 |
| autoencoder | repair_only | eps=0 | — | 0.03% | 3.15% | 3,881 / 4,006 |
| autoencoder | fgsm_mlp | eps=0.05 | — | 0.28% | 3.05% | 3,881 / 4,006 |
| autoencoder | fgsm_mlp | eps=0.1 | — | 0.77% | 3.25% | 3,881 / 4,006 |
| autoencoder | fgsm_mlp | eps=0.2 | — | 0.85% | 1.85% | 3,881 / 4,006 |
| autoencoder | fgsm_mlp | eps=0.35 | — | 1.21% | 2.07% | 3,881 / 4,006 |
| autoencoder | pgd_mlp | eps=0.05 | — | 0.28% | 3.05% | 3,881 / 4,006 |
| autoencoder | pgd_mlp | eps=0.1 | — | 0.77% | 3.25% | 3,881 / 4,006 |
| autoencoder | pgd_mlp | eps=0.2 | — | 1.00% | 2.12% | 3,881 / 4,006 |
| autoencoder | pgd_mlp | eps=0.35 | — | 1.11% | 2.20% | 3,881 / 4,006 |
| autoencoder | adaptive_pgd | eps=0.05,w=0.5 | — | 0.28% | 3.05% | 3,881 / 4,006 |
| autoencoder | adaptive_pgd | eps=0.1,w=0.5 | — | 0.77% | 3.25% | 3,881 / 4,006 |
| autoencoder | adaptive_pgd | eps=0.2,w=0.5 | — | 1.00% | 2.17% | 3,881 / 4,006 |
| autoencoder | adaptive_pgd | eps=0.35,w=0.5 | — | 1.13% | 2.25% | 3,881 / 4,006 |
| autoencoder | hopskipjump_lgbm | queries=25 | 107 | 0.69% | 4.00% | 145 / 150 |
| autoencoder | hopskipjump_lgbm | queries=50 | 369 | 0.00% | 3.33% | 145 / 150 |
| autoencoder | hopskipjump_lgbm | queries=100 | 1,420 | 0.69% | 4.00% | 145 / 150 |
| isolation_forest | repair_only | eps=0 | — | 0.00% | 0.62% | 3,981 / 4,006 |
| isolation_forest | fgsm_mlp | eps=0.05 | — | 0.08% | 0.62% | 3,981 / 4,006 |
| isolation_forest | fgsm_mlp | eps=0.1 | — | 0.20% | 0.57% | 3,981 / 4,006 |
| isolation_forest | fgsm_mlp | eps=0.2 | — | 0.40% | 0.50% | 3,981 / 4,006 |
| isolation_forest | fgsm_mlp | eps=0.35 | — | 0.43% | 0.42% | 3,981 / 4,006 |
| isolation_forest | pgd_mlp | eps=0.05 | — | 0.08% | 0.62% | 3,981 / 4,006 |
| isolation_forest | pgd_mlp | eps=0.1 | — | 0.20% | 0.57% | 3,981 / 4,006 |
| isolation_forest | pgd_mlp | eps=0.2 | — | 0.40% | 0.55% | 3,981 / 4,006 |
| isolation_forest | pgd_mlp | eps=0.35 | — | 0.43% | 0.57% | 3,981 / 4,006 |
| isolation_forest | adaptive_pgd | eps=0.05,w=0.5 | — | 0.08% | 0.62% | 3,981 / 4,006 |
| isolation_forest | adaptive_pgd | eps=0.1,w=0.5 | — | 0.20% | 0.57% | 3,981 / 4,006 |
| isolation_forest | adaptive_pgd | eps=0.2,w=0.5 | — | 0.43% | 0.57% | 3,981 / 4,006 |
| isolation_forest | adaptive_pgd | eps=0.35,w=0.5 | — | 0.45% | 0.60% | 3,981 / 4,006 |
| isolation_forest | hopskipjump_lgbm | queries=25 | 107 | 0.00% | 1.33% | 148 / 150 |
| isolation_forest | hopskipjump_lgbm | queries=50 | 369 | 0.00% | 1.33% | 148 / 150 |
| isolation_forest | hopskipjump_lgbm | queries=100 | 1,420 | 0.00% | 1.33% | 148 / 150 |
| ensemble | repair_only | eps=0 | — | 0.02% | 0.02% | 4,005 / 4,006 |
| ensemble | fgsm_mlp | eps=0.05 | — | 1.20% | 1.20% | 4,005 / 4,006 |
| ensemble | fgsm_mlp | eps=0.1 | — | 1.30% | 1.30% | 4,005 / 4,006 |
| ensemble | fgsm_mlp | eps=0.2 | — | 1.17% | 1.17% | 4,005 / 4,006 |
| ensemble | fgsm_mlp | eps=0.35 | — | 1.45% | 1.45% | 4,005 / 4,006 |
| ensemble | pgd_mlp | eps=0.05 | — | 0.02% | 0.02% | 4,005 / 4,006 |
| ensemble | pgd_mlp | eps=0.1 | — | 0.02% | 0.02% | 4,005 / 4,006 |
| ensemble | pgd_mlp | eps=0.2 | — | 0.17% | 0.17% | 4,005 / 4,006 |
| ensemble | pgd_mlp | eps=0.35 | — | 0.17% | 0.17% | 4,005 / 4,006 |
| ensemble | adaptive_pgd | eps=0.05,w=0.5 | — | 0.02% | 0.02% | 4,005 / 4,006 |
| ensemble | adaptive_pgd | eps=0.1,w=0.5 | — | 0.05% | 0.05% | 4,005 / 4,006 |
| ensemble | adaptive_pgd | eps=0.2,w=0.5 | — | 0.07% | 0.07% | 4,005 / 4,006 |
| ensemble | adaptive_pgd | eps=0.35,w=0.5 | — | 0.07% | 0.07% | 4,005 / 4,006 |
| ensemble | hopskipjump_lgbm | queries=25 | 107 | 76.00% | 76.00% | 150 / 150 |
| ensemble | hopskipjump_lgbm | queries=50 | 369 | 76.00% | 76.00% | 150 / 150 |
| ensemble | hopskipjump_lgbm | queries=100 | 1,420 | 76.67% | 76.67% | 150 / 150 |
| ensemble | transfer_mlp_to_tree | eps=0.2 | — | 0.17% | 0.17% | 4,005 / 4,006 |

ASR (detected frauds) counts only frauds the detector caught before the
attack, which is the honest denominator for evasion.
