# Machine Learning Project — 90-Day Repeat Purchase Prediction

Data Science with Advanced Analytics (NOVA IMS, MSc DSAA-BA 2026/27) · Machine Learning homework · Group 31

### Authors

- Lucas Carvalho da Rocha: 20260526
- Saad Dennoun: 20260529
- Lucas Monteiro Tobias: 20260614
- Leo Abert: 20260574

**Predict whether a purchase is followed by another purchase of the same customer within 90 days; score F1 on the positive class with hard 0/1 labels.**

## Project status (20 Oct 2026)

**Where we are**
- The four methodological errors of the 18 Oct version are fixed in this code, and every number is re-measured on `data/raw`.
- The fixed version beats the "everyone repeats" baseline on the same rows (0.7404 vs 0.7215), so it is the version handed in on Mon 26 Oct 17:59.
- What was wrong and what the code does now: `docs/CURRENT_STATE.md` §3; the rules and their tests: `docs/CHANGES.md`.

**What changes for you**
- Every number in the 18 Oct PDF changed; the margin over the baseline (about 0.02 F1) is the evidence, not the raw F1.
- Learn the three cleaning rules, the date-cut folds with the ≥ 150 / ≥ 2 rule, and the selection inside the inner folds before the oral defence.
- Version04 is on Kaggle as the reference score of this code; the team picks the final submission together.

**What to do now**
1. Run `make setup && make reproduce` once, so your machine is ready (about 6 minutes).
2. Take one slot in the table below and be able to derive every item in it.
3. Read `docs/DESIGN.md`, "Questions an examiner will ask".
4. Change `src/`, `tests/` or the notebook only through a pull request.

**Timeline**

| Date | Event |
|---|---|
| 18 Oct | Hand-in v1 |
| 19 Oct | External review; fixes approved |
| 20 Oct | Fixes merged, numbers re-measured, Version04 written |
| 26 Oct 17:59 | Final hand-in (Moodle) and Kaggle final submission |
| after 26 Oct | The "Later" items in `docs/CHANGES.md` |

## Team
| Name | Slot |
|---|---|
| Lucas Carvalho da Rocha | to be agreed |
| Saad Dennoun | to be agreed |
| Lucas Monteiro Tobias | to be agreed |
| Leo Abert | to be agreed |

Each slot owner leads the questions on that part; every member still answers questions on every part (project brief).

| Slot | Owns | Must be able to derive |
|---|---|---|
| 1 | validation design | why time blocks, why 90 days, the ≥ 150 / ≥ 2 fold rule, GroupKFold as the pessimistic check, pooled vs mean F1 |
| 2 | cleaning and preprocessing | sentinel/negative → missing, window clamp, median + indicator + first-buyer zero, log1p, scaling, one-hot with rare levels |
| 3 | feature selection | Spearman + MI, RFE with CV, RMS per source, shadow controls, consensus, permutation importance |
| 4 | model and metric | logistic regression, C grid on ROC-AUC, F1 and the $2p/(1+p)$ baseline, nested cutoff, the six-algorithm line |

## Task
- Target: `repeat_purchase_90d`: 1 if the same customer buys again within the next 90 days, else 0. It exists in `train.csv` only.
- Metric: F1 on class 1, with hard labels. The cut-off τ is tuned inside each training fold, never on the rows it is scored on.
- Output: one 0/1 label for every row of `test.csv`, keyed by an unchanged `ID`, in the `sample_submission.csv` format.
- Hand-in: notebook + 2-page PDF (`Homework_Group31.*`) and a Kaggle CSV, by 26.10.2026 17:59. Briefs: `docs/brief/`.

## Data dictionary
The four Kaggle competition files go in `data/raw/`, which is not committed (`data/` is gitignored): download them from the competition page. `data/sample/` is a small deterministic subset, committed for the tests and `make reproduce`.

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
git clone <repository-url> && cd machine_learning_project_2026_09
make setup        # locked environment from uv.lock + notebook output stripping
make reproduce    # clean-tree check, lint, tests, full run on data/sample -> reports/sample/
```

Full data (the four Kaggle files in `data/raw/`), in this order:

```bash
make data           # cleaning audit -> reports/clean_audit.md
make oof            # out-of-fold run -> reports/oof.md, reports/feature_importance.md
make compare        # six algorithms + grid search -> reports/models.md, reports/models.json
make predict-tuned  # next free reports/submissions/ML_Group_31_VersionNN.csv, tuned model
make deliver        # executed notebook, standalone notebook, zip and 2-page PDF -> deliverables/
```

`make help` lists every target. The hand-in settings (group name, file stems, page cap, row counts) are in `handin.yml`.

## Results
Measured on `data/raw`, time-ordered primary splitter, pooled out-of-fold:

| Measure | After the fixes | 18 Oct version |
|---|---|---|
| OOF F1, primary (time-ordered blocks, 90-day embargo) | 0.7404 | 0.7437 |
| Constant-positive F1 on the same rows | 0.7215 | 0.7211 |
| OOF F1, secondary (customer-disjoint GroupKFold) | 0.7489 | 0.7509 |
| Nested tuned F1 (logistic regression) | 0.7483 | 0.7472 |
| Consensus features | 11 | 22 |
| τ per outer fold | 0.27, 0.22, 0.47, 0.35, 0.34 | 0.03, 0.38, 0.45, 0.35, 0.36 |

The 18 Oct fold 1 predicted 100 % positive; after the fixes every fold predicts between 58 % and 95 % positive. Per-fold detail and the algorithm comparison: `docs/CURRENT_STATE.md` §2.

Submissions in `reports/submissions/`: `Version04` uses the tuned model of this code; `Version02` the tuned model of 18 Oct; `Version01` and `Version03` are identical (untuned logistic regression). The hand-in files are in `reports/handin/`.

## Layout
- `src/project/`: package: loading and validation (`data`), cleaning audit (`audit`), features, splitters, preprocessing and model (`model`), feature selection (`select`), out-of-fold run (`pipeline`), algorithm comparison, prediction, settings (`config`).
- `tests/`: pytest suite, including the contract tests C1–C18 described in `docs/DESIGN.md`.
- `notebooks/1.0-la-homework.ipynb`: the homework notebook (graded items 1–4), outputs stripped.
- `scripts/`: sample builder, figure, benchmark, environment check, hand-in assembler.
- `reports/`: measured results, figure, submissions, hand-in files.
- `docs/`: `DESIGN.md` (choices, contracts, design notes 3a–3c, examiner questions), `CURRENT_STATE.md`, `CHANGES.md`, `AI_USE.md`, `brief/` (course briefs; copies with invisible white text removed, pages otherwise identical; the official files are on the course Moodle page).

## AI use
See `docs/AI_USE.md`.
