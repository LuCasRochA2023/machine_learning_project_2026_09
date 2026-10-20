# Planned changes

**Fix the four weaknesses of `docs/CURRENT_STATE.md` inside the code, re-measure every number on `data/raw`, and re-deliver only if the new primary OOF F1 still beats the constant-positive F1 on the same rows. Report the new number honestly even if it is lower.**

> **Status, 19 Oct 2026: none of R1–R5 is in this code yet.** They are being implemented and reviewed now and arrive in one update (merge deadline Fri 24 Oct 2026 18:00, hand-in Mon 26 Oct 17:59). Until then the code and every number in `docs/CURRENT_STATE.md` are the 18 Oct version.

## Takeaways
- R1: selection must refit its preprocessing inside every inner fold and score with average precision.
- R2: cut time blocks on dates; validate a fold only with ≥ 150 rows and ≥ 2 inner folds.
- R3: three cleaning rules; the spend clamp comes after the imputer.
- R4: KNN uses numeric columns only; mutual information gets a discrete-column mask.
- R5: rerun everything and submit the tuned model as Version04.
- Never tune anything to recover the old 0.7437.

## Do next
- Merge by 2026-10-24 18:00, or hand in the 18 Oct files unchanged.
- Keep Version02 on Kaggle until Version04 exists.

How to read: one section per change, with the rule that is fixed and the test that proves it; the order of work comes last.

## R1 Feature selection fully inside the inner folds
- **Mechanism:** a hand-written RFECV loop replaces scikit-learn's `RFECV`. For every inner fold:
  - fit a selection-time preprocessing on the inner-train rows only;
  - eliminate one source column per step;
  - score `average_precision` on the inner-validation rows at every retained count.

  The retained count $n^*$ maximises the mean curve across inner folds. A final elimination to $n^*$ then runs on the whole training fold.
- **Why not `RFECV(Pipeline(...))`:** scikit-learn ranks importances against its input columns, and one-hot encoding changes the column count. A short probe will confirm this. If the probe passes, the `Pipeline` route is allowed with the same importance function.
- **One number per source column:**
  - importance = root mean square of $|\text{coef}|$ over that source's transformed columns;
  - for this the selection-time preprocessing also standardises the one-hot block;
  - the deployed model's preprocessing does not change.
- **Noise rule:**
  - a source is kept only if its importance exceeds the larger of the two control importances (`random_noise`, `shadow`) in the same fold;
  - the controls must never be retained, and a retained control raises an error.
- **Test:** no preprocessing fit sees rows outside the inner-train rows. The scorer is `average_precision`. There is one importance per source, and every kept source beats both controls. The one-hot block has unit variance on inner-train rows.

## R2 A non-degenerate first fold
- **Blocks on dates:** sort by `purchase_date` and cut the 6 blocks on the sorted unique dates, so no date is split across blocks. The inner splitter uses the same rule. `n_blocks = 6` and the 90-day embargo stay.
- **Validity rule:** an outer fold is validated only if its embargoed training part has ≥ 150 rows and the inner splitter yields ≥ 2 folds. These are new settings (`outer_min_train = 150`, `inner_min_folds = 2`), separate from `inner_min_train = 30`.
- **Reporting:**
  - the per-fold table in `reports/oof.md` becomes: fold, train rows, inner folds, τ, features kept, predicted positive;
  - one line gives the validation rows per block.
- **If a validated fold still predicts 100 % positive on `data/raw`:** stop and report the measured line. Do not re-cut the blocks.
- **Test:**
  - per fold, $\max(\text{train date}) + 90\text{ d} < \min(\text{valid date})$;
  - no date appears in two blocks;
  - every validated fold meets the ≥ 150 / ≥ 2 rule;
  - the reported fold count equals the yielded count;
  - a synthetic fixture covers the skip branch;
  - no validated fold predicts 0 % or 100 % positive.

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
- **Test:** the existing cleaning tests (C2–C4) are extended to both sample files, plus tests for the clamp and the first-buyer fill.

## R4 Nominal-aware distances and dependence
- **KNN:** the comparison's KNN sees only the standardised numeric columns, through both numeric branches (so `customer_tenure_days` is included). No one-hot or indicator column enters. This applies to every KNN fit: comparison, grid search and nested score.
- **Mutual information:** `mutual_info_classif` receives `discrete_features` = True exactly on the one-hot and indicator columns.
- **Test:** the KNN preprocessing outputs no categorical or indicator column. The discrete mask matches the transformed column count and positions.

## R5 Re-measure and re-deliver
- Rerun the out-of-fold run and the algorithm comparison on `data/raw`.
- Update the notebook narrative and `reports/features.md` to the new numbers. The PDF must stay at 2 pages and stay honest about the margin over the baseline.
- `make predict-tuned` writes `ML_Group_31_Version04.csv`: 986 rows, columns `ID` and `repeat_purchase_90d`.
- `make deliver` rebuilds the three `Homework_Group31.*` files.
- **Consistency check:** the reports and the notebook carry the same numbers to 4 dp. Two runs with the same seed give identical out-of-fold arrays and identical submission bytes.
- **Stop rule:** if the new primary OOF F1 is at or below the constant-positive F1 on the same rows, do not re-deliver; the 18 Oct files stand.
- Kaggle upload of Version04 and the Moodle hand-in are done by a team member before 2026-10-26 17:59.

## R6 Clean team copy
Done by this repository:
- `docs/DESIGN.md` has headed design notes 3a, 3b and 3c for every pointer in the code;
- no file refers to the tooling used to build it.

The one exception is `docs/AI_USE.md`, which names the AI tools used.

## Later (after the hand-in)
The external review also raised points that do not change the homework result. They are deliberately left until after 26 Oct; the details are in the follow-up task:
- a full permutation-importance report;
- `make predict` from a clean clone, and the tests that skip without the full data;
- saving the out-of-fold predictions to a file (`reports/oof.json`);
- code tidying;
- README completeness;
- an independent recomputation of the feature-selection result (contract C10);
- a full model evaluation.

## Order of work
1. Record the current test count, then write the failing tests for R2.
2. Implement R2 (date blocks, validity rule, per-fold table).
3. Implement R3 (rules 1–2 in cleaning, rule 3 and the clamp inside the model `Pipeline`).
4. Implement R1 (hand-written RFECV loop, RMS importance, controls).
5. Implement R4 (numeric-only KNN, discrete mask).
6. Rerun on `data/raw` and apply the stop rule.
7. Write Version04 with the tuned model.
8. Update the notebook and `reports/features.md`, then run `make deliver`.
9. Run `make reproduce`, open the pull request, hand in.

**Open risk:** RFECV inside every inner fold multiplies fit time. Time the full run before step 8.
