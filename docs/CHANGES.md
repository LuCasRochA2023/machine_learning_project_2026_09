# Changes made for the hand-in

**The four weaknesses of the 18 Oct code are fixed inside the code and every number is re-measured on `data/raw`; the new primary OOF F1 (0.7404) still beats the constant-positive F1 on the same rows (0.7215), so the fixed version is the one handed in.**

> **Status, 20 Oct 2026: R1–R6 are in this code.** The numbers in `docs/CURRENT_STATE.md` and in the README are the re-measured ones.

## Takeaways
- R1: selection refits its preprocessing inside every inner fold and scores with average precision.
- R2: time blocks are cut on dates; a fold counts only with ≥ 150 rows and ≥ 2 inner folds.
- R3: three cleaning rules; the spend clamp comes after the imputer.
- R4: KNN uses numeric columns only; mutual information gets a discrete-column mask.
- R5: report the re-measured number even when lower; 0.7404 replaced 0.7437.
- Never tune anything to recover the old 0.7437.

## Do next
- Upload `Version04` to Kaggle as a reference score; the team selects the final submission together.
- Hand in the three `Homework_Group31.*` files on Moodle before Mon 26 Oct 2026 17:59.

How to read: one section per change, with the rule that is fixed and the test that proves it; the deferred points come last.

## R1 Feature selection fully inside the inner folds
- **Mechanism:** a hand-written RFECV loop replaces scikit-learn's `RFECV`. For every inner fold:
  - fit a selection-time preprocessing on the inner-train rows only;
  - eliminate one source column per step;
  - score `average_precision` on the inner-validation rows at every retained count.

  The retained count $n^*$ maximises the mean curve across inner folds. A final elimination to $n^*$ then runs on the whole training fold.
- **Why not `RFECV(Pipeline(...))`:** `RFECV` validates its input as numeric before the `Pipeline` runs, so the raw string columns fail; and one-hot encoding changes the column count the importances refer to.
- **One number per source column:**
  - importance = root mean square of $|\text{coef}|$ over that source's transformed columns;
  - for this the selection-time preprocessing also standardises the one-hot block;
  - the deployed model's preprocessing does not change.
- **Noise rule:**
  - a source is kept only if its importance exceeds the larger of the two control importances (`random_noise`, `shadow`) in the same fold;
  - the controls are never retained, and a retained control raises an error.
- **Test (C10):** no preprocessing fit sees rows outside the inner-train rows. The scorer is `average_precision`. There is one importance per source, and every kept source beats both controls. The one-hot block has unit variance on inner-train rows.
- **Result:** 11 consensus features (22 before); 5 to 26 kept per fold.

## R2 A non-degenerate first fold
- **Blocks on dates:** sort by `purchase_date` and cut the 6 blocks on the sorted unique dates, so no date is split across blocks. The inner splitter uses the same rule. `n_blocks = 6` and the 90-day embargo stay.
- **Validity rule:** an outer fold is validated only if its embargoed training part has ≥ 150 rows and the inner splitter yields ≥ 2 folds (`outer_min_train = 150`, `inner_min_folds = 2`), separate from `inner_min_train = 30`.
- **Reporting:** the per-fold table in `reports/oof.md` is fold, train rows, inner folds, τ, features kept, predicted positive; one line gives the validation rows per block.
- **Test (C8, C8b):**
  - per fold, $\max(\text{train date}) + 90\text{ d} < \min(\text{valid date})$;
  - no date appears in two blocks;
  - every validated fold meets the ≥ 150 / ≥ 2 rule;
  - the reported fold count equals the yielded count;
  - a synthetic fixture covers the skip branch;
  - no validated fold predicts 0 % or 100 % positive.
- **Result:** 5 validated folds, none skipped; predicted positive per fold 58 % to 95 % (fold 1 was 100 %).

## R3 Three cleaning rules
The order is fixed: **clean (rules 1, 2a, 2b) → impute (median + indicator, then the rule 3 zero-fill) → clamp (rule 2c) → `log1p` → scale.**

1. **Impossible prior values.** When `prior_purchase_count > 0`, `prior_mean_purchase_value` and `prior_max_purchase_value` become missing if they exceed `prior_total_spend × 1.001`. Their missing indicator is then 1.
2. **`spend_365d` consistency.**
   - (a) If `purchase_count_365d == 0`, set `spend_365d = 0`.
   - (b) A present value outside `[spend_180d, prior_total_spend × 1.001]` becomes missing.
   - (c) A missing value stays missing through cleaning. It is imputed (fold-train median, indicator 1), then clipped row-wise into `[spend_180d, prior_total_spend]` by a step with no fitted state.

   Afterwards, $\text{spend\_180d} \le \text{spend\_365d} \le \text{prior\_total\_spend}$ holds on every row: on training folds, on validation rows and on the cleaned test file.
3. **First-time buyers.** For rows with `prior_purchase_count == 0`, the seven history columns are filled with 0 and their indicator set to 1. These are `prior_std_gap_days`, `prior_mean_gap_days`, `prior_std_purchase_value`, `prior_mean_purchase_value`, `days_since_previous_purchase`, `prior_min_purchase_value` and `prior_max_purchase_value`. Repeat buyers keep the fold-train median of the non-missing values.

- **Unchanged:** the existing sentinel cap and the four non-negative bounds.
- **Test (C2, C4, C4b, C4c):** the cleaning tests cover both sample files, plus the clamp and the first-buyer fill.
- **Result:** on `data/raw`, 98 train rows and 1 test row differ from the window bound by float noise only, none beyond it.

## R4 Nominal-aware distances and dependence
- **KNN:** the comparison's KNN sees only the standardised numeric columns, through both numeric branches (so `customer_tenure_days` is included). No one-hot or indicator column enters. This applies to every KNN fit: comparison, grid search and nested score.
- **Mutual information:** `mutual_info_classif` receives `discrete_features` = True exactly on the one-hot and indicator columns.
- **Test (C15, C16):** the KNN preprocessing outputs no categorical or indicator column. The discrete mask matches the transformed column count and positions.
- **Result:** KNN 0.7294 (0.7281 before).

## R5 Re-measure and re-deliver
- The out-of-fold run and the algorithm comparison were rerun on `data/raw`; the numbers are in `docs/CURRENT_STATE.md` §2.
- **Stop rule:** re-deliver only if the new primary OOF F1 beats the constant-positive F1 on the same rows. It does: 0.7404 vs 0.7215.
- `ML_Group_31_Version04.csv`: tuned logistic regression, 986 rows, columns `ID` and `repeat_purchase_90d`.
- The three `Homework_Group31.*` files are rebuilt (`reports/handin/`); the PDF has exactly 2 pages.
- **Test (C17):** the reports and the notebook carry the same numbers to 4 dp; two runs with the same seed give identical out-of-fold arrays and identical submission bytes.

## R6 Clean team copy
- `docs/DESIGN.md` has headed design notes 3a, 3b and 3c for every pointer in the code.
- No file refers to the tooling used to build it; the one exception is `docs/AI_USE.md`, which names the AI tools used.

## Later (after the hand-in)
The external review also raised points that do not change the homework result. They are deliberately left until after 26 Oct:
- a full permutation-importance report;
- `make predict` from a clean clone, and the tests that skip without the full data;
- saving the out-of-fold predictions to a file (`reports/oof.json`);
- code tidying;
- README completeness;
- an independent recomputation of the feature-selection result (contract C10);
- a full model evaluation.
