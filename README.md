# Predicting repeat purchases

Machine Learning group project, Group 31, MSc in Data Science and Advanced Analytics, NOVA IMS, 2026/27: Lucas Carvalho da Rocha, Saad Dennoun, Lucas Monteiro Tobias and Leo Abert.

**Repository:** [github.com/LuCasRochA2023/machine_learning_project_2026_09](https://github.com/LuCasRochA2023/machine_learning_project_2026_09)

For every purchase by a wholesale distributor's customers, we predict whether the same customer buys again within 90 days. The predictions go to the course's Kaggle competition, which scores F1 on the repeats.

## Files

| File | What it is |
|---|---|
| `final_solutions.ipynb` | The final solution only: cleaning, features, the final model and the Kaggle submission, with the choices of the full notebook fixed (C = 0.01, 25 columns, cutoff 0.48) |
| `Group31_RepeatPurchase.ipynb` | The full experiment: every comparison that led to those choices, the holdout and the open-ended section, saved with its outputs |
| `preprocessing.py` | The course's file from the week 10 practical, unchanged; the notebooks import `FoldPreprocessor`, `PreparedEstimator` and `CachedSearchCV` from it |
| `environment.yml` | The packages the notebooks need |
| `data/raw/` | `train.csv`, `test.csv`, `clientes.csv` |

## Run it

1. The hand-in zip already holds the four data files in `data/raw/`. With a copy of the repository instead, download them from the competition's Data tab and put them in `data/raw/` (or beside the notebooks).
2. Create the environment and register it as a Jupyter kernel, then pick `ml_group31` as the notebook's kernel (VS Code finds conda environments without the last line). The course's `machine_learning` environment runs the notebooks as well.

   ```bash
   conda env create -f environment.yml
   conda activate ml_group31
   python -m ipykernel install --user --name ml_group31
   ```

3. Run all cells from the top.
   - `final_solutions.ipynb` runs in a few seconds and writes `submissions/ML_Group_31.csv`, the Kaggle submission.
   - `Group31_RepeatPurchase.ipynb` runs in about 6 to 12 minutes, depending on the machine; section 8's search over boosting and the MLP takes the most. It writes the same submission file and `metrics.json`, the numbers the text prints.

   The saved outputs and the Kaggle file come from a run on 16 processor threads. On another thread count or processor, probabilities can change in their last digits, and where two cutoffs or two columns score almost alike, the choice between them can flip. On 4 threads, the holdout F1 was 0.7739 instead of 0.7815, and 13 of the 986 test predictions differed.

## What the notebooks do

`Group31_RepeatPurchase.ipynb` follows the project brief's outline, parts I to V. Every choice is made on five time-ordered folds of the training purchases: each fold trains on earlier purchases and is validated on a later block, with a gap longer than 90 days in between, so no training label looks into the period it is scored on. The last year of the training file is held out and scored once, at the end. `final_solutions.ipynb` repeats only the steps of the final model, with those choices written in.

| On the holdout year | F1 |
|---|---|
| Final model: logistic regression on the 25 columns our feature selection keeps | 0.7815 |
| Predicting a repeat for every purchase | 0.7381 |
| The sample submission's rule (three or more purchases in the past year) | 0.7741 |

The full notebook's last section, *The results in one place*, lists the main result of each section.

## AI use
The group used AI coding assistants for drafting code and text.