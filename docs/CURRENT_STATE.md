# Current state

**The model beats the "everyone repeats" baseline by only about 0.02 F1, and four known weaknesses may inflate or distort even that, so treat 0.7437 as provisional until the planned fixes are re-measured.**

## Takeaways
- Treat the margin over the baseline (0.7437 vs 0.7211) as the evidence, not the raw F1.
- Fold 1 predicts everyone positive, so it adds no evidence; it needs to be fixed or excluded.
- Feature selection still sees inner validation rows during preprocessing, so the selection is optimistic.
- Three data inconsistencies reach the model unhandled.
- KNN distances and mutual information treat one-hot columns as ordinary numbers.
- Kaggle currently has the tuned Version02; Version01 and Version03 are the same file.

## Do next
- Learn the four errors in §3: an examiner can ask why each one was wrong.
- When the fixes land, review each one against `docs/PLANNED_CHANGES.md`, and re-learn the new numbers before the oral defence.

How to read: section 1 lists what exists, section 2 the measured numbers, section 3 what is wrong with them.

## 1. What is built
- **Cleaning** (`src/project/data.py`), identical for train and test:
  - sentinel values of $10^9$ (any value $\ge 10^6$) and impossible negatives become missing;
  - the 65 train rows that are empty in every predictor are dropped.
- **Customer join**: left join of `clientes.csv` on `customer_id`. It keeps `country_or_region`, `commercial_region` and `island`; coverage is 100 % in train and test.
- **Features**: `month` and `weekday` from the purchase date, plus the supplied columns minus identifiers (`ID`, `customer_id`, raw date, `document_series`).
- **Preprocessing** (one scikit-learn `Pipeline`, fitted on training folds only):
  - numeric: median imputation with a missing indicator, then `log1p`, then standard scaling;
  - nominal: a constant `"missing"` level and one-hot encoding with rare levels grouped.
- **Validation**:
  - primary: 6 contiguous time-ordered blocks with an expanding window and a 90-day embargo;
  - secondary: GroupKFold(5) on `customer_id`.
  - The primary stays primary because 94.5 % of test rows belong to customers seen in train (`reports/clean_audit.md`).
- **Feature selection**, inside every training fold:
  - a Spearman filter ($|\rho| > 0.95$) and a mutual-information rank;
  - then RFECV with logistic regression on inner time-ordered folds;
  - `random_noise` and a permuted shadow copy serve as controls;
  - the final set is the consensus across folds (22 features).
- **Model**: L2 logistic regression. The threshold τ is tuned on inner out-of-fold probabilities of each training fold.
- **Comparison**: six algorithms on the primary splitter, then a grid search on the strongest, with a nested score.
- **Tests**: pytest suite with contract tests C1–C14 (`docs/DESIGN.md`).
- **Hand-in, 18 Oct**: notebook, 2-page PDF (`reports/handin/`), Kaggle CSVs (`reports/submissions/`).

## 2. Measured numbers (data/raw)
| Measure | Value |
|---|---|
| OOF F1, primary | 0.7437 |
| Constant-positive F1, same rows | 0.7211 |
| OOF F1, secondary | 0.7509 |
| Nested tuned F1, logistic regression C = 0.1 | 0.7472 |
| Consensus features | 22 |
| Pooled τ (final model) | 0.32 |

Per outer fold of the primary splitter (`reports/oof.md`):

| Fold | τ | Features kept | Predicted positive |
|---|---|---|---|
| 1 | 0.03 | 7 | 100 % |
| 2 | 0.38 | 7 | 73 % |
| 3 | 0.45 | 26 | 55 % |
| 4 | 0.35 | 30 | 68 % |
| 5 | 0.36 | 26 | 72 % |

Algorithm comparison (pooled OOF F1, same splitter; baseline 0.7211): logistic regression 0.7437, random forest 0.7377, histogram gradient boosting 0.7372, KNN 0.7281, Gaussian naive Bayes 0.6730, decision tree 0.6557.

Submissions: `Version01` and `Version03` are byte-identical (untuned, C = 1). `Version02` is the tuned model (C = 0.1).

## 3. Known errors (open) and their fixes
All four are **open in this code**. Each is fixed by the change with the same number in `docs/PLANNED_CHANGES.md`, due with the next update (merge deadline Fri 24 Oct 2026 18:00, hand-in Mon 26 Oct 17:59).

| Error | Fixed by | Status |
|---|---|---|
| R1 Selection leak | R1 + re-measure (R5) | open |
| R2 Degenerate first fold | R2 + re-measure (R5) | open |
| R3 Unhandled inconsistencies | R3 + re-measure (R5) | open |
| R4 Wrong distance and dependence scales | R4 + re-measure (R5) | open |

Other findings of the external review are known but deliberately left until after the hand-in; see `docs/PLANNED_CHANGES.md`, *Later*.

- **R1 Selection leak.**
  - *Problem:* the preprocessing is fitted on the whole training fold before RFECV splits it into inner folds. Each inner fold's scaling and imputation have therefore seen its own validation rows.
  - *Second problem:* RFECV is scored with F1 at a fixed 0.5 cut-off, while the model itself uses a tuned τ.
  - *Third problem:* the noise control is compared with a nominal variable's single largest dummy, which favours many-level nominals.
  - *Effect:* the 22 features and the 0.7437 may be slightly optimistic.
- **R2 Degenerate first fold.**
  - *Problem:* blocks are cut by row count and fold 1's threshold is tuned on the smallest inner folds, so τ collapses.
  - *Effect:* τ falls to 0.03 and the fold predicts everyone positive, which is exactly the constant baseline. That fold is in the pooled score without being evidence.
- **R3 Unhandled inconsistencies.**
  - `prior_mean_purchase_value` and `prior_max_purchase_value` sometimes exceed `prior_total_spend`, which is impossible.
  - `spend_365d` is sometimes missing or outside the range set by `spend_180d` and `prior_total_spend`.
  - First-time buyers have no history, yet their history columns are imputed with the median of repeat buyers.
- **R4 Wrong distance and dependence scales.**
  - KNN measures distance over one-hot and indicator columns as if they were continuous.
  - Mutual information treats those columns as continuous too.
  - *Effect:* the KNN score in the comparison and the mutual-information rank are distorted.
