# Design notes

Three design notes (3a validation, 3b cleaning, 3c model and selection), the contract tests that pin them, the alternatives rejected, and the questions an examiner will ask. Every number is measured on `data/raw` and lives in `reports/`.

## 3a validation split

- Primary: rows sorted by `purchase_date`, six contiguous blocks cut on whole dates (no date in two blocks), expanding window, 90-day embargo: fold-train rows dated within 90 days of the validation start are dropped, so no training label is defined by a purchase inside the validation window. The inner splitter uses the same rule.
- A fold is validated only if its embargoed training part has ≥ 150 rows and the inner splitter yields ≥ 2 folds (`outer_min_train = 150`, `inner_min_folds = 2`, `inner_min_train = 30`). On raw all 5 folds validate.
- Secondary: GroupKFold(5) on `customer_id`, reported without threshold tuning.
- Why time-ordered is primary: train precedes test by 98 days and 94.52 % of test rows belong to customers seen in train (`reports/clean_audit.md`); the swap rule keeps `time`.

## 3b cleaning rules

Order, fixed: clean (rules 1, 2a, 2b) → impute (fold-train median + indicator, then the rule 3 zero-fill) → clamp (rule 2c) → `log1p` → scale.

- Sentinels ($\ge 10^6$; the data carry $10^9$) and impossible negatives become missing with an indicator; every legitimate maximum is below $3.1 \times 10^5$. The 65 train rows empty in every predictor are dropped.
1. Impossible prior values: with `prior_purchase_count > 0`, `prior_mean_purchase_value` and `prior_max_purchase_value` above `prior_total_spend × 1.001` become missing, indicator 1.
2. `spend_365d` consistency: (a) `purchase_count_365d == 0` → `spend_365d = 0`; (b) a present value outside `[spend_180d, prior_total_spend × 1.001]` becomes missing; (c) after imputation a stateless row-wise step clips it into `[spend_180d, prior_total_spend]`, so $\text{spend}_{180d} \le \text{spend}_{365d} \le \text{prior total}$ holds on every row of fold-train, validation and the cleaned test file. On raw, 98 train rows and 1 test row differ from the bound by float noise only, none beyond it, so there is no further rule.
3. First-time buyers (`prior_purchase_count == 0`): the seven history columns (`prior_std_gap_days`, `prior_mean_gap_days`, `prior_std_purchase_value`, `prior_mean_purchase_value`, `days_since_previous_purchase`, `prior_min_purchase_value`, `prior_max_purchase_value`) are set to 0 with indicator 1; repeat buyers keep the fold-train median of the non-missing values.
- No winsorising: the IQR flags come from zero-inflated columns, not from errors. Structural nulls stay as signal through the indicator.
- `clientes.csv`: left join on `customer_id`; only `country_or_region`, `commercial_region`, `island` enter (low cardinality; the rest are identifiers or half empty; `customer_since_year` extrapolates). Nominal columns: constant `"missing"` level, one-hot with `min_frequency`.

## 3c model and feature selection

- Model: L2 logistic regression, $\min_w \sum_i \log(1+e^{-y_i w^\top x_i}) + \tfrac{1}{2C}\|w\|^2$; near-balanced target, coefficients to read in the defence. C = 0.1 from one ROC-AUC grid over all training rows on inner time folds (inner ROC AUC 0.7824, `algorithms.py:178-196`, `models.md:17-18`); the nested F1 0.7483 re-runs that grid inside each outer fold, choosing C = 0.1, 0.01, 1.0, 0.1, 0.01 (`models.md:19-20`).
- Metric: $F_1 = 2PR/(P+R)$ on hard labels. Constant-positive $F_1 = 2p/(1+p) = 0.7173$ at $p = 0.5592$ on full raw train, 0.7215 on the validated rows. τ per outer fold maximises F1 on inner out-of-fold probabilities of fold-train only; margin $0.7404 - 0.7215 = 0.0189$ (`features.md:31`), earned on blocks never used to pick τ or C; predicted-positive share 0.58–0.95 per fold.
- Selection, inside every training fold: Spearman filter ($|\rho| > 0.95$) walking the columns in mutual-information order (one-hot and indicator columns flagged discrete), then a hand-written recursive elimination: per inner fold, fit a selection-time preprocessing on inner-train only, eliminate one source column per step ranked by per-source importance, score `average_precision` on inner-valid at every retained count; $n^*$ = argmax of the mean curve; final elimination to $n^*$ on the whole fold-train. Average precision $= \sum_k (R_k - R_{k-1}) P_k$ needs no threshold, so selection does not depend on τ; ROC-AUC tunes C and PR-AUC picks the feature count because neither needs a cutoff; F1 is then scored at the cutoff tuned on inner out-of-fold rows (`features.md:19`).
- Per-source importance = RMS of $|\text{coef}|$ over the source's transformed columns of a selection-time preprocess that standardises the one-hot block as well: one scale, one number per source, never the max over a nominal's dummies. A source is retained only if that importance strictly exceeds the larger of the two control importances (`random_noise`, seeded permuted `shadow`) in the same fold (`select.py:227-236`); a retained control raises `ValueError` rather than being stripped. Consensus across folds: 11 features.
- Six-algorithm comparison on the same folds and τ protocol; logistic regression is the homework model and also the strongest row (0.7404; random forest 0.7402, `models.md`). KNN sees the standardised numeric branches only (`model.py:319-323`).

## Contracts (`tests/test_contracts.py`)

- C2 Sentinel removal plus rule 1: after `clean`, on both sample files, `(col <= prior_total_spend * 1.001) | col.isna()` holds on every row with `prior_purchase_count > 0` for both prior columns; the indicator is 1 wherever rule 1 blanked; `(X.abs().max() < cap).all()`.
- C3 Row drop: `len(clean(train)) == n - n_all_null` (65 on raw), counted on the raw frame before rules 1–2 create NaNs; no all-null predictor row remains; `purchase_count_365d` has zero nulls after `clean`.
- C4 Bounds with rule 2a/2b: iterate the bound table from `project.config` on both sample files (the sample holds 42 masked rows with `purchase_count_365d > 0` and 7 with `== 0`).
- C4b Clamp and nested-window invariant: zero violations of $\text{spend}_{180d} \le \text{spend}_{365d} \le \text{prior total}$ on fold-train, transformed validation rows and transformed `clean(test)`; the clamp step has no fitted state (`fit` on one fold, identical `transform` on another; `test_contracts.py:696`).
- C4c First-buyer imputation: first buyers equal 0 with indicator 1 in the seven history columns; repeat buyers keep the fold-train median, equal to the median of the non-null fold-train values; the imputer is fitted on fold-train only.
- C8 Embargo: per fold $\max(\text{train date}) + 90\,\text{d} < \min(\text{valid date})$, strict because blocks are cut on unique dates (`test_contracts.py:803`); no date in two blocks; every validated fold meets ≥ 150 / ≥ 2; the reported fold count equals the yielded count; a synthetic fixture covers the skip branch.
- C8b No degenerate fold: `0 < pred_share < 1` per validated fold; `reports/oof.md` carries `fold | train rows | inner folds | tau | features kept | predicted positive` and one `block_rows` line.
- C10 Selection inside the folds: no preprocessing `fit` sees rows outside the inner fold-train; scorer is `average_precision`; controls absent from every retained set; one importance per source and every retained source beats both controls in the same fold; the selection-time one-hot block has unit variance on inner-train rows.
- C15 KNN input: the KNN preprocessing outputs no categorical or indicator column.
- C16 Mutual information: `discrete_features` mask has the transformed column count, True exactly on one-hot and indicator columns; the MI Series index equals the source list.
- C17 Measured delivery: `reports/oof.md`, `reports/models.md`, `reports/features.md` and the notebook carry the same primary OOF F1, same-rows baseline, τ per fold, retained count, nested F1, secondary F1 and six-algorithm table to 4 dp; two runs with `settings.seed` give identical OOF arrays and identical submission bytes; the handout PDF has exactly 2 pages; the submission has 986 rows.

## Design choices

- Benchmark: `clean`/`engineer` are O(n), CPU/wall ≈ 1, no concurrency case (`reports/benchmark.md`).
- Patterns: pandera at module edges, pydantic-settings for config, frozen dataclasses for `RawData`/`OOFResult`/`Prepared`/`Fold`; `FunctionTransformer` for the stateless clamp vs a `TransformerMixin` subclass for the first-buyer fill; a `ColumnTransformer` subclass drops the auxiliary first-buyer flag (`model.py:399`).

## Alternatives rejected

- GroupKFold as primary — 94.52 % of test rows belong to train customers; τ tuned on an unseen-customer population would under-predict class 1 against the 0.7173 floor.
- Time-sorted and customer-disjoint folds — late folds, where recurrence is highest, would lose most validation rows; F1 would be measured on a population the test set is not.
- Clip negatives to 0 / drop sentinel rows — clipping fabricates same-day repurchases; dropping breaks the one-label-per-test-row contract.
- `TargetEncoder` for `transport_method` — a second encoder path and a fold-fitted target leak hidden inside the preprocessing `Pipeline`.
- `RFECV(Pipeline(preprocess, LR))` with a per-source `importance_getter` — `RFECV` validates its input as numeric before the `Pipeline` runs (`ValueError: could not convert string to float`), and one-hot changes the column count the importances refer to; the hand-written loop implements the same curve.
- Strip controls silently after elimination — C10 would become unfalsifiable; a selector retaining noise would ship green.
- Non-nested grid search as the headline tuned score — the nested 0.7483 is reported instead (`models.md`).

## Questions an examiner will ask

- 3a Why time-ordered blocks with a 90-day embargo? A label at date $t$ is $y_t = \mathbb{1}[\exists\, \text{purchase in } (t, t+90]]$, so any fold-train row with $t > \min(\text{valid}) - 90$ has a label determined inside the validation window; dropping those rows makes fold-train labels independent of validation purchases. Pooling blocks 2..6 gives a forward-chained estimate of F1 at deployment ("later rows of mostly known customers"). Ignoring the embargo biases F1 upward; the customer-disjoint secondary 0.7489 vs primary 0.7404 shows the recurrence bias is small.
- 3b Why median + indicator, and why zero for first buyers? Median imputation assumes the missing value's conditional location is the fold-train median and is robust under the 27 skewed columns; the indicator makes the missingness mechanism its own regressor, so $\mathbb{E}[y \mid x_{\text{miss}}]$ is not forced to equal $\mathbb{E}[y \mid x = \tilde m]$. For first buyers that assumption is false (the median comes from repeat buyers; on the sample 0 of 142 first-buyer rows carry a value), so the seven history columns are set to 0 and the indicator keeps the information. The clamp is stateless, so it cannot leak.
- 3c Why is τ not 0.5? F1 rewards recall on a 56 % positive class, so the optimum sits below 0.5; τ is tuned inside fold-train only and never on the validation block. Evidence: `model.py`, `tests/test_contracts.py`.
- Q: How do you know selection did not pick noise? `random_noise` and a seeded permuted copy enter every fold; a source survives only if the elimination keeps it and its RMS $|\text{coef}|$ strictly exceeds both controls, with a raise otherwise. Evidence: `select.py:227-236`, C10. Four consensus features sit below the controls in the permutation table (`reports/feature_importance.md`); that table is interpretation only: permutation measures F1 drop at one τ with high fold variance, selection uses the refit coefficient.
- Q: How does a first buyer get a value for `prior_mean_gap_days` in the test set? The fold-fitted median is overwritten by 0 wherever `prior_purchase_count == 0`, and the flag enters as auxiliary input even when it is not a selected feature, so test rows are treated identically. Evidence: `model.py:92-131`, `model.py:251-265`, `predict.py:70`, `test_contracts.py:712-746`.
- Q: Why is KNN not run on the same matrix as the other models? One-hot dummies and indicators dominate a Euclidean distance over standardised numerics and carry no metric meaning, so KNN sees the two numeric branches only; the comparison still shares cleaning, folds and τ protocol. Evidence: `model.py:319-323`, `test_contracts.py:1112-1125`, `models.md:7`.
- Q: Does the 94.5 % customer overlap inflate your score? The customer-disjoint secondary scores 0.7489, within 0.01 of the primary, so recurrence is not the source of the F1. Evidence: `reports/clean_audit.md`, `reports/features.md`.

## Check yourself

1. Which function drops fold-train rows inside the embargo, and what inequality does the C8 test assert per fold?
2. Why is the time-ordered splitter primary, and which measured number decides it?
3. By how much does the primary OOF F1 beat the same-rows constant-positive baseline on raw, which C does Version04 use and where does that C come from, and why is Version04 cut at τ = 0.39 while the pooled τ is 0.42?
