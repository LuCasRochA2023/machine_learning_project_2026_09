# Out-of-fold evaluation

## Measured

- measured: oof_f1_primary = 0.7437 (design note 3c expects > 0.7173; constant-positive on validated rows 0.7211)
- measured: tau_per_fold = [0.03, 0.38, 0.45, 0.35, 0.36] (design note 3c expects all in (0, 1), none at (0.01, 0.99); at bound: []; near-bound folds (tau within 0.05 of a bound): [1])
- measured: retained_features = 22 (design note 3c expects >= 5, random_noise absent: True)
- measured: oof_f1_secondary = 0.7509 (design note 3c: reported, no threshold)

## Primary folds

| fold | tau | features kept | predicted positive |
|---|---|---|---|
| 1 | 0.03 | 7 | 1.00 |
| 2 | 0.38 | 7 | 0.73 |
| 3 | 0.45 | 26 | 0.55 |
| 4 | 0.35 | 30 | 0.68 |
| 5 | 0.36 | 26 | 0.72 |

Pooled OOF threshold (final model): 0.32

## Consensus features

- purchase_count_90d
- payment_type
- salesperson
- transport_method
- commercial_region
- month
- weekday
- purchase_count_365d
- Total Desc_ Linha
- customer_tenure_days
- prior_purchase_count
- prior_max_purchase_value
- prior_mean_gap_days
- prior_std_gap_days
- purchase_count_30d
- spend_90d
- purchase_count_180d
- spend_365d
- commercial_zone
- warehouse
- country_or_region
- island
