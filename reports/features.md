---
title: "Homework — Group 31: pipeline structure and rationale"
geometry: margin=1.6cm
fontsize: 9pt
---

![Pipeline stages; blue stages are fitted on training folds only.](reports/figures/pipeline.png){width=100%}

**Task.** Predict whether a customer buys again within 90 days of a transaction (`repeat_purchase_90d`). Metric: F1 on the positive class with hard labels. Training rows precede the test rows by about three months, and 94.5 % of test rows belong to customers who also appear in train.

**1. Cleaning (row-wise, identical for train and test).** Two columns carry a sentinel of $10^9$ and four columns hold negative values that cannot occur (gaps and spends are non-negative), in both files. We set values $\ge 10^6$ and the negatives to missing instead of dropping or clipping: dropping would lose test rows that must be predicted, and clipping would invent same-day repurchases. Train has 65 rows empty in every predictor; they are dropped. Winsorising is not used: the IQR flags come from zero-inflated columns, not from errors.

**2. Customer table.** `clientes.csv` is left-joined on its unique key `customer_id` (row count unchanged, coverage 100 %). Only country, commercial region and island are kept: they are low-cardinality; the other columns are identifiers or half empty. `customer_since_year` is dropped because tenure already exists and its latest levels can only belong to recent customers, so a raw integer would extrapolate. Features from the date are `month` and `weekday` only: a year feature cannot extrapolate into the test period.

**3. Pre-processing inside the model pipeline.** Numeric: median imputation with a missing-indicator (first-purchase nulls are structural, so the null is itself a signal), `log1p` (27 of 29 numeric columns are skewed; the step refuses negatives), standard scaling. Nominal: constant `"missing"` level and one-hot with rare and unseen levels grouped (`transport_method` has 80 levels in train and 29 in test). Everything is one scikit-learn `Pipeline`, so it is fitted on training folds only; nothing is fitted on `test.csv`.

**4. Feature selection (inside every training fold).** Identifier-like columns (`ID`, `customer_id`, raw date, `document_series`) never enter. The provided `random_noise` column and a seeded permuted copy are kept as controls. A Spearman filter ($|\rho|>0.95$) and a mutual-information rank precede RFECV with the final estimator on inner time-ordered folds. The final set is the consensus of the outer folds (retained in more than half): 22 features; both controls are never retained. A feature stays only if RFECV ranks it above both controls; when a control survives RFECV, the tie-break is the coefficient magnitude in the final refit, which must exceed that of both controls in the same fold. Permutation importance is reported for interpretation only.

**5. Model.** L2 logistic regression: the simplest model all members can defend, with coefficients to read. The cut-off threshold $\tau$ is a parameter: a constant "everyone repeats" prediction already scores $F_1 = 2p/(1+p) = 0.7173$, so $\tau$ is tuned inside each training fold on inner out-of-fold probabilities, never on its own validation block.

**6. Assessment.** Primary: rows sorted by date, six contiguous blocks, expanding window, and fold-train rows within 90 days of the validation start removed, so no training label is defined by a purchase inside the validation window. Secondary: GroupKFold on `customer_id` (customer-disjoint, a pessimistic check). Pooled out-of-fold results:

| quantity | value |
|---|---|
| F1, primary (time blocks, embargo) | 0.7437 |
| constant-positive F1 on the same rows | 0.7211 |
| F1, secondary (customer-disjoint) | 0.7509 |
| $\tau$ per outer fold | 0.03, 0.38, 0.45, 0.35, 0.36 |
| final $\tau$ (pooled OOF) | 0.32 |

The margin over the constant baseline is small (about 0.02), so we do not claim a large effect; the first fold has little history, hence its extreme $\tau$. The two splitters agree within 0.01, so the customer overlap does not inflate the time-ordered estimate.

**7. Prediction.** The model is refit on all cleaned training rows with the consensus features and the pooled $\tau$, then scores every row of `test.csv`; `ID` is kept unchanged and the file follows `sample_submission.csv`. Seeds come from one settings object, and `make reproduce` reruns everything from the committed sample.
