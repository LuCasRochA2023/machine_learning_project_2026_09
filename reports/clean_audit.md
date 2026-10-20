# Clean audit

## Anomaly counts (raw)

| file | check | column | rows |
|---|---|---|---|
| train | sentinel >= cap | prior_mean_purchase_value | 16 |
| train | sentinel >= cap | spend_365d | 15 |
| train | negative | days_since_previous_purchase | 16 |
| train | negative | prior_mean_gap_days | 16 |
| train | negative | prior_mean_purchase_value | 16 |
| train | negative | spend_365d | 15 |
| train | all-null row | (all predictors) | 65 |
| train | null in payment/salesperson/warehouse/transport/spend_365d | (any) | 925 |
| test | sentinel >= cap | prior_mean_purchase_value | 2 |
| test | sentinel >= cap | spend_365d | 2 |
| test | negative | days_since_previous_purchase | 2 |
| test | negative | prior_mean_gap_days | 2 |
| test | negative | prior_mean_purchase_value | 2 |
| test | negative | spend_365d | 2 |
| test | all-null row | (all predictors) | 0 |
| test | null in payment/salesperson/warehouse/transport/spend_365d | (any) | 145 |

## Customer overlap and clientes coverage

- train_customers: 610
- test_customers: 206
- shared_customers: 184
- test_rows_with_train_customer: 0.9452
- clientes_coverage_train: 1.0000
- clientes_coverage_test: 1.0000

## Positive rate, last 6 train months (after clean)

| purchase_date | rows | positive_rate |
|---|---|---|
| 2024-09 | 42 | 0.7381 |
| 2024-10 | 69 | 0.7681 |
| 2024-11 | 87 | 0.4253 |
| 2024-12 | 72 | 0.5833 |
| 2025-01 | 48 | 0.6458 |
| 2025-02 | 30 | 0.6000 |

## C8 swap rule

- primary splitter by rule: `time` (config default: `time`)
