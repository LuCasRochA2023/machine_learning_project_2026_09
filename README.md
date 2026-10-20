# Machine Learning Project 

## Data Science with Advanced Analytics 

### Authors

- Lucas Carvalho da Rocha: 20260526
- Saad Dennoun: 20260529
- Lucas Monteiro Tobias 20260614



Machine Learning (NOVA IMS, MSc DSAA-BA 2026/27), homework, Group 31.

**Predict whether a purchase is followed by another purchase of the same customer within 90 days; score F1 on the positive class with hard 0/1 labels.**

## Project status (19 Oct 2026)

**Where we are**
- Handed in on 18 Oct: notebook, 2-page PDF, Kaggle CSV (Version02, tuned model). This repository is exactly that version.
- An external review found four methodological errors in it (list below). None is fixed in this code yet.
- The fixes are being implemented and reviewed now; they land in one update by Fri 24 Oct 18:00. If they are not ready by then, the 18 Oct files are handed in unchanged on Mon 26 Oct 17:59.

**What you can trust today**

| Item | Status | Note |
|---|---|---|
| Cleaning rules | stands | extended by R3 |
| Customer join and features | stands | — |
| Validation design (time-ordered blocks, 90-day embargo) | stands | block cutting changes with R2 |
| Feature-selection method (filter + RFECV with noise controls) | method stands | implementation leaks (R1) |
| Logistic regression as the model | stands | — |
| OOF F1 0.7437 vs baseline 0.7211 | provisional | re-measured after the fixes; may fall |
| Kaggle Version02 | current upload | replaced by Version04 after the fixes |
| Notebook and PDF | 18 Oct version | rewritten after the fixes |

**What is wrong**

| Error | What happens in the code | Why it matters | Fix |
|---|---|---|---|
| R1 Selection leak | Preprocessing is fitted on the whole training fold before the inner selection folds split it, and RFECV is scored at a fixed 0.5 cut-off. | The 22 features and the 0.7437 may be optimistic. | Refit preprocessing inside every inner fold, score with average precision, and compare each feature with the noise controls on one scale. |
| R2 Degenerate first fold | Blocks are cut by row count and fold 1's threshold is tuned on the smallest inner folds, so τ collapses to 0.03 and the fold predicts everyone positive. | That fold adds the constant baseline to the pooled score, not evidence. | Cut blocks on dates, validate a fold only with ≥ 150 training rows and ≥ 2 inner folds, and report rows per fold. |
| R3 Unhandled inconsistencies | Prior mean/max values exceed the prior total, `spend_365d` is missing or outside its window, and first-time buyers get repeat-buyer medians. | The model learns from impossible values. | Three cleaning rules: blank impossible values, clamp `spend_365d` after imputation, zero-fill first buyers with an indicator. |
| R4 Wrong scales | KNN distances and mutual information treat one-hot and indicator columns as continuous. | The KNN score and the mutual-information ranking are distorted. | KNN on standardised numeric columns only; mutual information gets a discrete-column mask. |

Details and tests for each fix: `docs/PLANNED_CHANGES.md`; why each one is wrong: `docs/CURRENT_STATE.md` §3.

**What changes for you**
- Every number in this README and in the PDF will change. Expect the F1 to fall slightly; the margin over the baseline is the evidence, not the raw F1.
- The three cleaning rules and the new fold layout must be re-learned before the oral defence.
- Version04 replaces Version02 on Kaggle.
- The per-fold table in `reports/oof.md` gains the columns "train rows" and "inner folds".

**What to do now**
1. Run `make setup && make reproduce` once, so your machine is ready (about 6 minutes).
2. Read `docs/CURRENT_STATE.md` §3 and be able to explain each of the four errors in one sentence.
3. Read `docs/DESIGN.md`, "Questions an examiner will ask".
4. Do not change `src/`, `tests/` or the notebook until the fix update is merged; open an issue instead.
5. After the merge: re-read `docs/PLANNED_CHANGES.md` and compare the new numbers with the old ones below (this section is then kept as "Before the fixes").

**Timeline**

| Date | Event |
|---|---|
| 18 Oct | Hand-in v1 (this code) |
| 19 Oct | External review; fixes approved |
| by 24 Oct 18:00 | Fix update merged, numbers re-measured, Version04 uploaded |
| 26 Oct 17:59 | Final hand-in: the fixed version, or the 18 Oct files if the merge slipped |
| after 26 Oct | The "Later" items in `docs/PLANNED_CHANGES.md` |

## Team
| Name | Student no. | Main responsibilities |
|---|---|---|
| Leo Abert | to be added | data preparation |

Each member adds one row: name, student no., responsibilities (to be agreed).

## Task
- Target: `repeat_purchase_90d`: 1 if the same customer buys again within the next 90 days, else 0. It exists in `train.csv` only.
- Metric: F1 on class 1, with hard labels. The cut-off τ is tuned inside each training fold, never on the rows it is scored on.
- Output: one 0/1 label for every row of `test.csv`, keyed by an unchanged `ID`, in the `sample_submission.csv` format.
- Hand-in: notebook + 2-page PDF (`Homework_Group31.*`) and a Kaggle CSV, by 26.10.2026 17:59. Briefs: `docs/brief/`.

## Data dictionary
Files are in `data/raw/`. These are the Kaggle competition files, committed for team use only, so the repository must stay private. `data/sample/` is a small deterministic subset for tests and `make reproduce`.

| File | Rows × columns | Content |
|---|---|---|
| `train.csv` | 6534 × 39 | one row per purchase occasion, with target |
| `test.csv` | 986 × 38 | later purchase occasions, same columns without target |
| `clientes.csv` | 1143 × 13 | optional customer table, joined on `customer_id` |
| `sample_submission.csv` | 986 × 2 | `ID`, `repeat_purchase_90d` (required submission format) |

Column groups of `train.csv` / `test.csv` (grouping as in the project brief):

| Group | Columns |
|---|---|
| Keys | `ID` (row and submission key), `customer_id` (join key), `purchase_date` (anonymised, order and gaps preserved) |
| Current monetary values | `Total a Pagar`, `Total Bruto`, `Total Liquido`, `Total Imp_`, `Total Portes`, `Total Desc_ Global`, `Total Desc_ Linha`, `Custo` |
| Current purchase detail | `N_ Detalhes`, `invoice_count_current_purchase` |
| Current categoricals | `payment_type`, `salesperson`, `commercial_zone`, `transport_method`, `warehouse`, `document_series` |
| Historical timing | `days_since_previous_purchase`, `customer_tenure_days`, `prior_purchase_count`, `prior_mean_gap_days`, `prior_std_gap_days` |
| Historical value | `prior_total_spend`, `prior_mean_purchase_value`, `prior_std_purchase_value`, `prior_min_purchase_value`, `prior_max_purchase_value` |
| Rolling frequency | `purchase_count_30d`, `purchase_count_90d`, `purchase_count_180d`, `purchase_count_365d` |
| Rolling spend | `spend_30d`, `spend_90d`, `spend_180d`, `spend_365d` |
| Control | `random_noise`: an extra numeric column with no expected signal, used as a noise control in selection |
| Target | `repeat_purchase_90d` (train only) |

`clientes.csv` holds `customer_id`, `country_or_region`, `commercial_region`, `island`, `municipality`, `city`, `postal_area`, `postal_code`, `street`, `address`, `customer_type` (always empty), `company_name` and `customer_since_year`. Only `country_or_region`, `commercial_region` and `island` enter the model (see `docs/DESIGN.md`, design note 3b).

## Run from a clean clone
Requirements: [uv](https://docs.astral.sh/uv/), GNU make, bash (Git Bash on Windows). `make deliver` additionally needs pandoc and a LaTeX engine.

```bash
git clone <repository-url> ml-repeat-purchase-group31 && cd ml-repeat-purchase-group31
make setup        # locked environment from uv.lock + notebook output stripping
make reproduce    # clean-tree check, lint, tests, full run on data/sample -> reports/sample/
```

Full data (`data/raw/`), in this order:

```bash
make data           # cleaning audit -> reports/clean_audit.md
make oof            # out-of-fold run -> reports/oof.md, reports/feature_importance.md
make compare        # six algorithms + grid search -> reports/models.md, reports/models.json
make predict-tuned  # next free reports/submissions/ML_Group_31_VersionNN.csv, tuned model
make deliver        # executed notebook, standalone notebook, zip and 2-page PDF -> deliverables/
```

`make help` lists every target. The hand-in settings (group name, file stems, page cap, row counts) are in `handin.yml`.

## Results of the 18 Oct version (before the fixes)
Measured on `data/raw`, time-ordered primary splitter, pooled out-of-fold:

| Measure | Value |
|---|---|
| OOF F1, primary (time-ordered blocks, 90-day embargo) | 0.7437 |
| Constant-positive F1 on the same rows | 0.7211 |
| OOF F1, secondary (customer-disjoint GroupKFold) | 0.7509 |
| Nested tuned F1 (logistic regression, C = 0.1) | 0.7472 |
| Consensus features | 22 |
| τ per outer fold | 0.03, 0.38, 0.45, 0.35, 0.36 |

Fold 1 predicts 100 % positive. `docs/CURRENT_STATE.md` explains why and lists the other known weaknesses. `docs/PLANNED_CHANGES.md` gives the fixes due before the hand-in.

Submissions in `reports/submissions/`: `Version01` and `Version03` are identical (untuned logistic regression); `Version02` uses the tuned model (C = 0.1). The handed-in PDF of 18 Oct is `reports/handin/Homework_Group31.pdf`.

## Layout
- `src/project/`: package: loading and validation (`data`), cleaning audit (`audit`), features, splitters, preprocessing and model (`model`), feature selection (`select`), out-of-fold run (`pipeline`), algorithm comparison, prediction, settings (`config`).
- `tests/`: pytest suite, including the contract tests C1–C14 described in `docs/DESIGN.md`.
- `notebooks/1.0-la-homework.ipynb`: the homework notebook (graded items 1–4), outputs stripped.
- `scripts/`: sample builder, figure, benchmark, environment check, hand-in assembler.
- `reports/`: measured results, figure, submissions, handed-in PDF.
- `docs/`: `DESIGN.md` (choices, contracts, design notes 3a–3c, examiner questions), `CURRENT_STATE.md`, `PLANNED_CHANGES.md`, `AI_USE.md`, `brief/` (course briefs; copies with invisible white text removed, pages otherwise identical; the official files are on the course Moodle page).

## AI use
See `docs/AI_USE.md`.
