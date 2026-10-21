---
title: "Homework — Group 31: pipeline structure and rationale"
geometry: margin=1.6cm
fontsize: 9pt
---

![Pipeline stages; blue stages are fitted on training folds only.](reports/figures/pipeline.png){width=100%}

**Task.** Predict whether a customer buys again within 90 days of a transaction (`repeat_purchase_90d`). Metric: F1 on the positive class with hard labels. Training rows precede the test rows by about three months, and 94.5 % of test rows belong to customers who also appear in train.

**1. Cleaning (row-wise, identical for train and test).** Two columns carry a sentinel of $10^9$ and four columns hold negative values that cannot occur (gaps and spends are non-negative), in both files. We set values $\ge 10^6$ and the negatives to missing instead of dropping or clipping: dropping would lose test rows that must be predicted, and clipping would invent same-day repurchases. Train has 65 rows empty in every predictor; they are dropped. Three consistency rules follow: a prior mean or maximum above `prior_total_spend` (tolerance 0.1 %) on a customer with a prior purchase becomes missing; `spend_365d` is 0 without a purchase in 365 days and missing outside $[\text{spend}_{180d}, \text{prior total}]$; after imputation it is clipped into that window. Winsorising is not used: the IQR flags come from zero-inflated columns, not from errors.

**2. Customer table.** `clientes.csv` is left-joined on its unique key `customer_id` (row count unchanged, coverage 100 %). Only country, commercial region and island are kept: they are low-cardinality; the other columns are identifiers or half empty. `customer_since_year` is dropped because tenure already exists and its latest levels can only belong to recent customers, so a raw integer would extrapolate. Features from the date are `month` and `weekday` only: a year feature cannot extrapolate into the test period.

**3. Pre-processing inside the model pipeline.** Numeric: median imputation with a missing-indicator (first-purchase nulls are structural, so the null is itself a signal; for first buyers the seven history columns are then set to 0 [structural zero-fill, practical week 3]), `log1p` (27 of 29 numeric columns are skewed; the step refuses negatives), standard scaling. Nominal: constant `"missing"` level and one-hot with rare and unseen levels grouped (`transport_method` has 80 levels in train and 29 in test). Everything is one scikit-learn `Pipeline`, so it is fitted on training folds only; nothing is fitted on `test.csv`.

**4. Feature selection (inside every training fold).** Identifier-like columns (`ID`, `customer_id`, raw date, `document_series`) never enter. The provided `random_noise` column and a seeded permuted copy are kept as controls. A Spearman rank-correlation filter ($|\rho|>0.95$) walks the columns in mutual-information order (one-hot and indicator columns flagged discrete) and keeps the higher-MI column of each redundant pair; mutual information removes nothing itself. Recursive feature elimination with cross-validation [T03 p26-27] then runs on inner time-ordered folds [practical week 5, TimeSeriesSplit]: the pre-processing is refitted on each inner-train, and PR-AUC (`average_precision`) on the inner-validation rows chooses the number of columns. A column's importance is the root mean square of its standardised coefficients, and it stays only if that exceeds the larger control importance in the same fold. The final set is the consensus of the outer folds (retained in more than half): 11 features (`Total Desc_ Linha`, `prior_mean_purchase_value`, `prior_min_purchase_value`, `prior_max_purchase_value`, `prior_std_gap_days`, `prior_purchase_count`, `purchase_count_30d`, `purchase_count_90d`, `purchase_count_180d`, `purchase_count_365d`, `customer_tenure_days`); both controls are never retained. Permutation importance is reported for interpretation only.

**5. Model.** L2 logistic regression: the simplest model all members can defend, with coefficients to read. The cutoff $\tau$ is a parameter: a constant "everyone repeats" prediction already scores $F_1 = 2p/(1+p) = 0.7173$, so $\tau$ is tuned (best-F1 cutoff [T04 p41]) inside each training fold on inner out-of-fold probabilities, never on its own validation block. The tuned Kaggle file (Version04) is the same logistic regression with $C = 0.1$ from one ROC-AUC grid over all training rows on inner time folds (inner ROC-AUC 0.7824); the nested cross-validation F1 0.7483 [T04 p21] re-runs that grid inside each outer fold (untuned 0.7404). ROC-AUC tunes $C$ and PR-AUC picks the feature count because both need no cutoff; F1 is then scored at the cutoff tuned on inner out-of-fold rows. Six algorithms are compared as a reported line only, and k-nearest neighbours sees standardised numerics only.

**6. Assessment.** Primary: rows sorted by date, six contiguous blocks cut on whole purchase dates, expanding window, a fold validated only with at least 150 training rows and 2 inner folds, and fold-train rows within 90 days of the validation start removed, so no training label is defined by a purchase inside the validation window (temporal leakage, 90-day gap [T04 p19]). Secondary: GroupKFold on `customer_id` (customer-disjoint, a pessimistic check). Pooled out-of-fold results:

| quantity | value |
|---|---|
| F1, primary (time blocks, embargo) | 0.7404 |
| constant-positive F1 on the same rows | 0.7215 |
| F1, secondary (customer-disjoint) | 0.7489 |
| $\tau$ per outer fold | 0.27, 0.22, 0.47, 0.35, 0.34 |
| final $\tau$ (pooled OOF; Version04 with tuned $C$) | 0.42 (0.39) |

The margin over the constant baseline is small (0.0189), so we do not claim a large effect; no fold predicts only one class (positive share 0.58 to 0.95). The two splitters agree within 0.01, so the customer overlap does not inflate the time-ordered estimate.

**7. Prediction.** The model is refit on all cleaned training rows with the consensus features and the pooled $\tau$, then scores every row of `test.csv`; `ID` is kept unchanged and the file follows `sample_submission.csv`. Seeds come from one settings object, and `make reproduce` reruns everything from the committed sample.
