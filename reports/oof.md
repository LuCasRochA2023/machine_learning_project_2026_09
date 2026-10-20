# Out-of-fold evaluation

## Measured

- measured: oof_f1_primary = 0.7404 (design note 3c expects > 0.7173; constant-positive on validated rows 0.7215)
- measured: tau_per_fold = [0.27, 0.22, 0.47, 0.35, 0.34] (design note 3c expects all in (0, 1), none at (0.01, 0.99); at bound: []; near-bound folds (tau within 0.05 of a bound): [])
- measured: retained_features = 11 (design note 3c expects >= 5, random_noise absent: True)
- measured: oof_f1_secondary = 0.7489 (design note 3c: reported, no threshold)

## Primary folds

| fold | train rows | inner folds | tau | features kept | predicted positive |
|---|---|---|---|---|---|
| 1 | 925 | 3 | 0.27 | 5 | 0.91 |
| 2 | 1931 | 3 | 0.22 | 7 | 0.95 |
| 3 | 3157 | 3 | 0.47 | 10 | 0.58 |
| 4 | 4233 | 3 | 0.35 | 26 | 0.69 |
| 5 | 5207 | 3 | 0.34 | 26 | 0.75 |

measured: block_rows = [1013, 1152, 1123, 1076, 1025, 1080]

Pooled OOF threshold (final model): 0.42

## Consensus features

- Total Desc_ Linha
- prior_mean_purchase_value
- purchase_count_90d
- purchase_count_365d
- prior_min_purchase_value
- prior_max_purchase_value
- prior_std_gap_days
- purchase_count_180d
- customer_tenure_days
- prior_purchase_count
- purchase_count_30d
