# Predicting Repeat Purchases

**Group 31 · Machine Learning · MSc in Data Science and Advanced Analytics · NOVA IMS · 2026/27**

Lucas Carvalho da Rocha, Saad Dennoun, Lucas Monteiro Tobias and Leo Abert

For each purchase, we predict whether the same customer will buy again within 90 days. The wholesale distributor can use these predictions to prioritize commercial outreach. The central question is whether a trained model improves on a simple rule that a sales team could apply directly.

The course’s Kaggle competition scores **F1 for repeat purchases**. In the latest saved development results, tuned logistic regression scored **0.7412** across five temporal folds. The simple purchase-frequency rule scored **0.7373**. The difference was small, and the five folds did not establish a clear advantage over the rule.

## Quick start

Open `main.ipynb` in Jupyter or VS Code, select the project kernel and choose **Run All**. The runner executes the Group 31 notebook once in a fresh Python kernel. The project notebook imports `preprocessing.py` automatically.

| File | Role |
|---|---|
| `main.ipynb` | Checks the inputs, runs the project and saves a timestamped copy with outputs |
| `Group31_RepeatPurchase.ipynb` | Contains the analysis, model selection, evaluation and Kaggle export |
| `preprocessing.py` | Supplies the course helpers `FoldPreprocessor`, `PreparedEstimator` and `CachedSearchCV` |

If both notebook names exist, the runner uses `Group31_RepeatPurchase(1).ipynb` first. Set `ORIGINAL` in the first code cell of `main.ipynb` to choose a specific copy.

## Reproduce the project

### 1. Arrange the files

Use the four CSVs from the course hand-in or the competition’s **Data** tab. Keep them together. The following layout works with the runner.

```text
project/
├── main.ipynb
├── Group31_RepeatPurchase.ipynb
├── preprocessing.py
├── environment.yml
└── data/
    └── raw/
        ├── train.csv
        ├── test.csv
        ├── clientes.csv
        └── sample_submission.csv
```

### 2. Create the environment

From the project root, use the supplied Conda environment if available.

```bash
conda env create -f environment.yml
conda activate ml_group31
python -m pip install nbclient nbformat ipykernel jupyter_client
python -m ipykernel install --user --name ml_group31 --display-name "Python (ml_group31)"
```

Alternatively, activate the course’s `machine_learning` environment and install the runner dependencies there. Select the corresponding interpreter in Jupyter or VS Code.

### 3. Run and verify

1. Start Jupyter or VS Code in the project root. If the working directory differs, set `ROOT` in the first code cell of `main.ipynb` to the project’s absolute path.
2. Select **Run All** in `main.ipynb`. Check the printed notebook name, data directory and Python executable. The runner searches `data/raw/`, then `data/`, then the project root. It uses the first directory containing all four CSVs.
3. Follow the cell counter. The runner clears previous outputs and adjusts the CSV paths in memory, leaving the source notebook unchanged. Model searches may take several minutes.
4. Wait for **Execução concluída.** Open the executed notebook in the printed run folder and review *The results in one place*. If a cell fails, the runner stops and saves a partial copy for inspection.

> Each run gets its own notebook copy. Back up any existing `metrics.json` or submission CSV you want to keep because the project reuses these filenames.

## Data and prediction target

Each row represents one purchase occasion, which can include several invoices. The target `repeat_purchase_90d` is 1 if another purchase occurs within the next 90 days, including day 90, and 0 otherwise.

| Input | Purpose |
|---|---|
| `train.csv` | 6,534 labeled purchase occasions and 39 columns. Removing 65 undated rows with no predictors leaves 6,469 dated purchases. |
| `test.csv` | 986 purchase occasions for which the model must predict a class. |
| `clientes.csv` | Customer attributes joined by `customer_id` with a many-to-one check. |
| `sample_submission.csv` | Required submission IDs and row order. Its predictions also provide a benchmark. |

The project reserves `ID` for submission and `customer_id` for linking purchase histories and customer records. It uses `random_noise` as a feature-selection check and excludes it from the final predictors.

## Modeling and evaluation

1. **Check the data.** Validate financial relationships and reconstruct missing or inconsistent values when prior purchases determine them. Distinguish an undefined purchase history from an unrecorded value.
2. **Build features.** Combine current purchase details with recency, frequency, spending, purchase intervals, calendar features and customer attributes available by the purchase date.
3. **Split by time.** Train on earlier purchases and validate on later blocks. Leave more than 90 days between them so that no training label depends on a purchase in the validation period. Apply the same rule to the inner folds.
4. **Select features and tune models.** Fit preprocessing within each training fold. Compare the project’s grouped coefficient ranking with recursive feature elimination, L1 selection and random forest importance. The main notebook ranks settings by inner ROC AUC and tunes the classification threshold for F1.
5. **Compare against two baselines.** One predicts a repeat for every purchase. The other predicts a repeat when `purchase_count_365d >= 3`. Compare models on the same validation rows.
6. **Evaluate and export.** Freeze the model, features and cutoff before scoring the holdout. Refit on the dated training purchases and export one binary prediction per test ID in the sample submission’s order.

The primary comparison covers logistic regression, Gaussian naive Bayes, k-nearest neighbors, pruned and unpruned decision trees, and random forest. Additional experiments cover histogram gradient boosting, a multilayer perceptron, soft voting and stacking.

## Results and version history

### Development results in the latest saved notebook

The supplied `(1)` copy reserves 360 days for the holdout. Its split contains 5,584 development purchases, 163 purchases in the gap and 722 holdout purchases. The table shows mean validation F1 across the five development folds.

| Approach | Mean F1 |
|---|---:|
| Tuned logistic regression | **0.7412** |
| Logistic regression before tuning | 0.7400 |
| Three-purchases rule | 0.7373 |
| Random forest before tuning | 0.7324 |
| Tuned random forest | 0.7291 |
| Always predict a repeat | 0.7155 |

All five inner searches chose `C = 0.1` for logistic regression. The final feature list contains 23 columns selected in at least three folds. The model beat the purchase-frequency rule in three of five folds. The corrected paired test gave p = 0.56, which leaves the size and direction of the advantage uncertain.

### Earlier reference run

The previous project README reports these scores for a separate, one-year holdout run. The latest supplied notebook has no saved output for its holdout, bootstrap or submission cells. Run it through the final section before reporting updated results.

| Approach | Earlier holdout F1 |
|---|---:|
| Logistic regression | 0.7815 |
| Three-purchases rule | 0.7741 |
| Always predict a repeat | 0.7381 |

The earlier team report also recorded a change from 25 to 24 features and from a 0.48 to a 0.49 cutoff when moving from 16 to 4 processor threads. That run scored 0.7739 on the holdout and changed 13 of 986 test predictions. Record the notebook version, environment, thread count and submission hash when reproducing a specific result.

**Interpreting the scores.** Development folds, the holdout and the Kaggle leaderboard evaluate different purchases. Compare alternatives on the same rows. The latest notebook reports that 21.2% of test purchases come from commercial zones unseen in training, so historical validation may not capture the full shift in customer mix.

## Output files

Paths are relative to the project root. The executed copy uses the source notebook’s filename with an `_executed` suffix.

| Path | Contents |
|---|---|
| `runs/<timestamp>/*_executed.ipynb` | Notebook with cell outputs, including partial progress after a cell error |
| `metrics.json` | Main project metrics written during execution |
| `submissions/ML_Group_31_Version05.csv` | Main project’s configured Kaggle submission |

Before uploading a CSV, verify that it has 986 rows, exactly one row per sample ID, the original ID order and only 0 or 1 in `repeat_purchase_90d`.

## Troubleshooting

| Symptom | Action |
|---|---|
| The runner cannot find an input | Check `ROOT`, the notebook filename and the location of all four CSVs. Input checks run before the first project cell. |
| Python cannot import `preprocessing` | Place the course’s `preprocessing.py` in the project root and check that its dependencies are installed in the selected kernel. |
| A project cell fails | Inspect the traceback and the partial copy in the newest run folder. Fix the issue in the source notebook or environment, then rerun `main.ipynb`. |
| Metrics appear after an interrupted run | Check the last completed cell and file timestamps. The main notebook updates an existing JSON file incrementally, so older entries may remain. |

## AI use

The group used AI coding assistants for drafting code and text. The project notebook documents the group’s contributions and AI use under **Group Member Contribution**.
