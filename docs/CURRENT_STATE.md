# Current state

**With the four fixes in, the model beats the "everyone repeats" baseline by about 0.02 F1 (0.7404 vs 0.7215) on folds that no longer leak or collapse; that margin, not the raw F1, is the evidence.**

## Takeaways
- Treat the margin over the baseline (0.7404 vs 0.7215) as the evidence, not the raw F1.
- No fold predicts everyone positive any more; the most extreme fold predicts 95 % positive.
- Feature selection now refits its preprocessing inside every inner fold; 11 features survive.
- Logistic regression and random forest tie (0.7404 vs 0.7402); logistic regression stays for explainability.
- The tuned model (nested F1 0.7483) is Version04, the reference score on Kaggle; the final submission is a team choice.

## Do next
- Learn the four fixes in §3: an examiner can ask what was wrong before and why the new rule is right.
- Learn the numbers in §2 before the oral defence; each slot owner in the README explains their row.

How to read: section 1 lists what exists, section 2 the measured numbers, section 3 what was wrong and how it is fixed, section 4 what is still weak.

## 1. What is built
- **Cleaning** (`src/project/data.py`), identical for train and test:
  - sentinel values of $10^9$ (any value $\ge 10^6$) and impossible negatives become missing;
  - prior mean/max purchase values above `prior_total_spend × 1.001` become missing (R3 rule 1);
  - `spend_365d` is set to 0 when there were no purchases in 365 days, and becomes missing when it lies outside `[spend_180d, prior_total_spend × 1.001]` (R3 rules 2a, 2b);
  - the 65 train rows that are empty in every predictor are dropped.
- **Customer join**: left join of `clientes.csv` on `customer_id`. It keeps `country_or_region`, `commercial_region` and `island`; coverage is 100 % in train and test.
- **Features**: `month` and `weekday` from the purchase date, plus the supplied columns minus identifiers (`ID`, `customer_id`, raw date, `document_series`).
- **Preprocessing** (one scikit-learn `Pipeline`, fitted on training folds only):
  - numeric: median imputation with a missing indicator, zero-fill with indicator for first-time buyers (R3 rule 3), a stateless clamp of `spend_365d` into `[spend_180d, prior_total_spend]` (R3 rule 2c), then `log1p`, then standard scaling;
  - nominal: a constant `"missing"` level and one-hot encoding with rare levels grouped.
- **Validation**:
  - primary: 6 time-ordered blocks cut on dates (no date in two blocks), expanding window, 90-day embargo;
  - a fold is validated only with ≥ 150 embargoed training rows and ≥ 2 inner folds;
  - secondary: GroupKFold(5) on `customer_id`.
  - The primary stays primary because 94.5 % of test rows belong to customers seen in train (`reports/clean_audit.md`).
- **Feature selection**, inside every training fold:
  - a Spearman filter ($|\rho| > 0.95$) and a mutual-information rank with one-hot and indicator columns marked discrete;
  - then a hand-written recursive elimination on inner time-ordered folds: the preprocessing is refitted on every inner-train part, and each step is scored with average precision;
  - importance per source column = root mean square of $|\text{coef}|$ over its standardised columns;
  - a source stays only if it beats both controls (`random_noise` and a permuted `shadow`) in the same fold;
  - the final set is the consensus across folds (11 features).
- **Model**: L2 logistic regression. The threshold τ is tuned on inner out-of-fold probabilities of each training fold.
- **Comparison**: six algorithms on the primary splitter (KNN on standardised numeric columns only), then a grid search with a nested score.
- **Tests**: pytest suite with contract tests C1–C18 (`docs/DESIGN.md`).
- **Hand-in, 26 Oct**: notebook, 2-page PDF and zip (`reports/handin/`), Kaggle CSV `Version04` (`reports/submissions/`).

## 2. Measured numbers (data/raw)
| Measure | Value |
|---|---|
| OOF F1, primary | 0.7404 |
| Constant-positive F1, same rows | 0.7215 |
| OOF F1, secondary | 0.7489 |
| Nested tuned F1, logistic regression | 0.7483 |
| Consensus features | 11 |
| Pooled τ (final model) | 0.42 |

Per outer fold of the primary splitter (`reports/oof.md`):

| Fold | Train rows | Inner folds | τ | Features kept | Predicted positive |
|---|---|---|---|---|---|
| 1 | 925 | 3 | 0.27 | 5 | 91 % |
| 2 | 1931 | 3 | 0.22 | 7 | 95 % |
| 3 | 3157 | 3 | 0.47 | 10 | 58 % |
| 4 | 4233 | 3 | 0.35 | 26 | 69 % |
| 5 | 5207 | 3 | 0.34 | 26 | 75 % |

Validation rows per block: 1013, 1152, 1123, 1076, 1025, 1080.

Algorithm comparison (pooled OOF F1, same splitter; baseline 0.7215): logistic regression 0.7404, random forest 0.7402, KNN 0.7294, Gaussian naive Bayes 0.7288, histogram gradient boosting 0.7282, decision tree 0.6496.

Grid search (ROC AUC on inner folds): `C` = 0.1 overall, best inner ROC AUC 0.7824; `C` chosen per outer fold: 0.1, 0.01, 1.0, 0.1, 0.01.

Submissions: `Version01` and `Version03` are byte-identical (untuned, C = 1); `Version02` is the tuned model of the 18 Oct code; `Version04` is the tuned model of this code.

## 3. Fixed errors
| Error | Status | Proved by |
|---|---|---|
| R1 Selection leak | fixed | C10 |
| R2 Degenerate first fold | fixed | C8, C8b |
| R3 Unhandled inconsistencies | fixed | C2, C4, C4b, C4c |
| R4 Wrong distance and dependence scales | fixed | C15, C16 |

- **R1 Selection leak.**
  - *Was:* the preprocessing was fitted on the whole training fold before RFECV split it, so each inner fold's scaling had seen its own validation rows; RFECV scored F1 at a fixed 0.5 cut-off; the noise control was compared with a nominal's single largest dummy.
  - *Now:* refit inside every inner fold, average precision as the selection score, one RMS importance per source against both controls.
- **R2 Degenerate first fold.**
  - *Was:* blocks cut by row count; fold 1's τ collapsed to 0.03 and the fold predicted everyone positive, adding the constant baseline to the pooled score.
  - *Now:* blocks cut on dates and the ≥ 150 / ≥ 2 validity rule; every fold predicts between 58 % and 95 % positive.
- **R3 Unhandled inconsistencies.**
  - *Was:* prior mean/max values above the prior total, `spend_365d` missing or outside its window, first-time buyers imputed with repeat-buyer medians.
  - *Now:* the three cleaning rules of §1; $\text{spend\_180d} \le \text{spend\_365d} \le \text{prior\_total\_spend}$ holds on every row.
- **R4 Wrong distance and dependence scales.**
  - *Was:* KNN distances and mutual information treated one-hot and indicator columns as continuous.
  - *Now:* KNN sees standardised numeric columns only; mutual information receives a discrete-column mask.

## 4. Still weak
- The margin over the baseline is about 0.02 F1; folds 1 and 2 still predict over 90 % positive.
- Features kept per fold range from 5 to 26, so the selection is unstable on the early, small folds.
- Random forest is within 0.0002 of logistic regression; the choice rests on explainability, not on score.
- The points deferred until after the hand-in are listed in `docs/CHANGES.md`, *Later*.
