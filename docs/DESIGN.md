# Design

## Design choices

- Time-ordered expanding folds with a 90-day embargo as primary, GroupKFold secondary → design note 3a — train precedes test by 98 days and 60 % of late test customers were seen earlier; swap rule measured at 94.52 % shared, no swap.
- Sentinels and negatives → NaN + indicator, structural nulls kept as signal, no winsorising, three clientes columns, one-hot with `min_frequency` → design note 3b — every legitimate max < 3.1 × 10⁵ versus the 10⁹ sentinel; IQR flags were zero inflation.
- L2 logistic regression as the homework model; six-algorithm list; class methods (filter + RFECV) for selection with controls → design note 3c — near-balanced target, oral-defence explainability, T03 contains no permutation importance.
- Noise floor on final-refit |coef| after RFECV, raise instead of strip → design note 3c — fold 4 of the sample retained the control with 929 rows.
- Benchmark: `clean`/`engineer` O(n), CPU/wall ≈ 1, no concurrency case.
- Patterns introduced: pandera at module edges, pydantic-settings for config, frozen dataclasses for `RawData`/`OOFResult`/`Prepared`.

## Contracts

- C1 Schemas: `load_raw(dir)` returns four frames validated by pandera; train has the 39 profiled columns with target int64 ∈ {0,1} and no null target; test has the same columns minus target; `ID` unique in train, test and sample_submission → test: `tests/test_contracts.py::test_schema` on `data/sample/` asserts column sets, dtypes, target values, `ID.is_unique`.
- C2 Sentinel removal: after `clean`, no numeric predictor holds a value ≥ 10⁸ and `prior_mean_purchase_value`, `spend_365d` max are below the plausibility cap set in `project.config` → test: the sample contains ≥ 1 sentinel row per column; assert `(X.abs().max() < cap).all()` (NaN-tolerant; `clean` turns sentinels into NaN by design).
- C3 Row drop: after `clean`, no train row has all predictors null; dropped-row count equals the count in the drop table in `project.config` → test: `clean(train).shape[0] == n - n_all_null`, with `n_all_null` computed in the test.
- C4 Negatives: after `clean`, every column in the outlier table in `project.config` satisfies its declared bound (e.g. gap-days ≥ 0 or NaN) → test: iterate the table from `project.config` and assert the bound.
- C5 Identifiers out: `ID`, `customer_id`, `purchase_date` (raw string), `random_noise`, `document_series` are absent from the model matrix returned by `build_matrix` → test: set disjointness.
- C6 Feature causality: engineered features are row-wise functions of the row plus the clientes join; recomputing on the sample truncated at any date d gives identical values for rows ≤ d → test: `features(df[df.date <= d])` equals `features(df).loc[df.date <= d]` with `pd.testing.assert_frame_equal`.
- C7 Join: left join on `customer_id` preserves row count and order, never duplicates, and only the approved clientes columns (`project.config`) enter → test: `len(after) == len(before)`, `ID` order unchanged.
- C8 Split: two splitters. Primary = time-ordered: rows sorted by `purchase_date`, 6 contiguous row blocks, expanding window (fold k trains on blocks 1..k, validates on block k+1), fold-train rows dated later than min(validation date) − 90 d dropped, so max train date + 90 d < min validation date per fold. Secondary = GroupKFold(5) on `customer_id`, train and validation customer sets disjoint in every fold. The reported OOF F1, τ and the Kaggle model use the primary; the secondary is the robustness number in `reports/benchmark.md`. Swap rule, applied from `reports/clean_audit.md`: if fewer than 50 % of test rows have a `customer_id` present in train, GroupKFold becomes primary and the swap is recorded → test: date arithmetic per fold on the time-ordered splitter; customer overlap == 0 for all folds of GroupKFold; both on the sample.
- C9 No leakage in fitting: imputer, power transform, scaler and encoder live inside one `sklearn.pipeline.Pipeline` with the estimator last, so they fit only on fold-train rows; order numeric = impute → skew transform → scale → test: step names and order of `make_pipeline()`; `transform` on a frame with an unseen `payment_type` level raises nothing and yields no NaN and the same column count.
- C10 Feature selection with class methods, inside the folds: `select_features(X_train, y_train)` receives fold-train only (T04 slide 19: no selection on the whole dataset) and applies (i) a filter step — drop one of each predictor pair with |Spearman ρ| > 0.95, rank by mutual information with the target (T03 slides 8–22) — then (ii) RFECV with the homework estimator on the primary splitter's inner folds (T03 slides 24–27); the consensus set across outer folds is the final feature set. `random_noise` and a seeded permutation shadow enter the candidate set as controls and must be absent from every fold's retained set; permutation importance of the final model is reported in `reports/feature_importance.md` for interpretation, not as the selection criterion → test: on the sample, `random_noise ∉ retained` and `shadow ∉ retained` in every fold; the function signature takes only fold-train arrays.
- C11 Metric: F1 on class 1 with hard labels, $F_1 = \dfrac{2PR}{P+R}$, computed by `sklearn.metrics.f1_score(y, ŷ, pos_label=1, average="binary")` on pooled out-of-fold predictions; constant-positive baseline $F_1 = \dfrac{2p}{1+p}$ with $p$ the train positive rate (0.7173 on raw) → test: `f1(y, ŷ)` on a fixed 10-element vector reproduces the hand value to 4 dp; `baseline_f1(y)` reproduces $2p/(1+p)$ to 4 dp; two runs with `config.seed` give identical OOF arrays.
- C12 Threshold: τ ∈ (0, 1) is chosen on fold-train OOF probabilities only and applied to the held-out fold; the reported OOF F1 never uses the validation fold to pick τ → test: per-fold τ returned alongside predictions; τ bounds; assert the function has no access to validation labels (signature takes only fold-train arrays).
- C13 Predictions: `project.predict` writes `ML_Group_31_Version<NN>.csv` with columns exactly `["ID", "repeat_purchase_90d"]`, row count == len(test), `ID` set and order equal to test.csv, values int ∈ {0,1}, no NaN → test: `tests/test_contracts.py -k predict` on the sample's full test.csv; on raw the count is 986.
- C14 Seeds and config: one `Settings` object (`pydantic-settings`) exposes `seed`, paths and the tables; defaults work with no `.env` present → test: instantiate in a temp cwd without `.env`; every random op in `src/` receives `settings.seed` (grep test: no bare `random_state=` literal in `src/`).

## Alternatives rejected

- GroupKFold as primary — rejected because 94.52 % of test rows belong to train customers (`reports/clean_audit.md:29`); cost of being wrong: τ tuned on an unseen-customer population under-predicts class 1 against the 0.7173 floor.
- Time-sorted AND customer-disjoint folds — rejected because late folds, where recurrence is highest, would lose most validation rows; cost: F1 measured on a population the test set is not.
- Clip negatives to 0 / drop sentinel rows — rejected because clipping fabricates same-day repurchases and dropping breaks C13 on test.
- `TargetEncoder` for `transport_method` — rejected as a second encoder path and leak surface; cost: a fold-fitted target leak hidden inside the preprocessing `Pipeline`.
- Strip controls silently after RFECV — rejected: C10 became unfalsifiable; cost: a selector retaining noise ships green.
- Non-nested grid search as the headline tuned score — rejected as the headline score; nested 0.7472 is reported instead (`reports/models.md:14`).

## Design notes

### 3a Validation split

Time-ordered expanding blocks with a 90-day embargo — the maths: a label at date $t$ is $y_t = \mathbb{1}[\exists\, \text{purchase in } (t, t+90]]$, so any fold-train row with $t > \min(\text{valid}) - 90$ has a label determined inside the validation window; dropping those rows (`split.py:69-73`) makes fold-train labels independent of validation purchases. Pooling blocks 2..6 gives a forward-chained estimate of out-of-sample F1 at deployment ("later rows of mostly known customers"). Ignoring the embargo biases F1 upward through label overlap; using customer-disjoint folds instead biases it downward, as the secondary 0.7509 vs primary 0.7437 gap shows is small here (`reports/features.md:25-27`).

### 3b Cleaning rules

Median + indicator, cap 10⁶, negatives → NaN, drop 65 all-null rows — the maths: median imputation assumes the missing value's conditional location is the fold-train median and is robust under the 27 skewed columns; the indicator makes the missingness mechanism (structural first purchase) its own regressor, so $\mathbb{E}[y\mid x_{\text{miss}}]$ is not forced to equal $\mathbb{E}[y\mid x = \tilde m]$. Winsorising at $p$ would replace real zeros in zero-inflated columns, altering the loss on the correct rows; it was not applied. Dropped: identifiers, `document_series` (constant in test), `customer_since_year` (extrapolates), high-cardinality or half-null clientes columns. Features fail the noise test when their final-refit |coef| does not strictly exceed both controls' in that fold (`select.py:104-113`); four consensus features sit below both controls in the permutation table, which is interpretation only: permutation measures F1 drop at one τ with high fold variance, whereas selection uses the refit coefficient.

### 3c Model and feature selection

L2 logistic regression, nested τ — the maths: minimise $\sum_i \log(1+e^{-y_i w^\top x_i}) + \tfrac{1}{2C}\|w\|^2$ with $C = 1$ (tuned $C = 0.1$); $F_1 = 2PR/(P+R)$ on hard labels; constant-positive $F_1 = 2p/(1+p) = 0.7173$ at $p = 0.5592$ (`model.py:51-54`, `tests/test_contracts.py:536-539`). τ per outer fold maximises F1 on inner OOF probabilities of fold-train (`model.py:122-167`), so the margin 0.7437 − 0.7211 = 0.0226 is earned on blocks never used to pick τ. Fold 1 has τ = 0.03 and predicts 1.00 positive: with little history the inner loop collapses to the constant baseline, which is why the margin, not the floor, is the evidence.

## Questions an examiner will ask

- Examiner Q1: "Why is τ not 0.5?" — F1 rewards recall on a 56 % positive class, so the optimum sits below 0.5; it is tuned inside fold-train only and never on the validation block. Evidence: `model.py:140-167`, `tests/test_contracts.py:556-565`.
- Examiner Q2: "How do you know selection did not pick noise?" — `random_noise` and a seeded permuted copy enter every fold; a feature survives only if RFECV keeps it and its refit |coef| strictly exceeds both controls, with a raise otherwise. Evidence: `select.py:137-174`, `tests/test_contracts.py:495-514`.
- Examiner Q3: "Does the 94.5 % customer overlap inflate your score?" — the customer-disjoint secondary scores 0.7509, within 0.01 of the primary, so recurrence is not the source of the F1. Evidence: `reports/clean_audit.md:26-29`, `reports/features.md:25-31`.

## Check yourself

1. Which function drops fold-train rows inside the embargo, and what inequality does the C8 test assert per fold?
2. Why was the time-ordered splitter kept as primary after the clean audit, and which measured number decided it?
3. By how much does the primary OOF F1 beat the constant-positive baseline on the validated rows, and why does fold 1 contribute nothing to that margin?
