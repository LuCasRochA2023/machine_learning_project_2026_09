# Predicting repeat purchases

Machine Learning group project, Group 31, MSc in Data Science and Advanced Analytics, NOVA IMS, 2026/27: Lucas Carvalho da Rocha, Saad Dennoun, Lucas Monteiro Tobias and Leo Abert.

For every purchase by a wholesale distributor's customers, the notebook predicts whether the same customer buys again within 90 days. Its predictions go to the course's Kaggle competition, which scores F1 on the repeats.

## Files

| File | What it is |
|---|---|
| `Group31_RepeatPurchase.ipynb` | The project notebook, saved with its outputs |
| `preprocessing.py` | The course practicals' file of weeks 6 to 10, unchanged; the notebook imports `FoldPreprocessor`, `PreparedEstimator` and `CachedSearchCV` from it |
| `environment.yml` | The packages the notebook needs |

## Run it

1. Download `train.csv`, `test.csv`, `clientes.csv` and `sample_submission.csv` from the competition's Data tab and put them in `data/raw/` (or beside the notebook).
2. Create the environment and register it as a Jupyter kernel, then pick `ml_group31` as the notebook's kernel (VS Code finds conda environments without the last line). The course's `machine_learning` environment runs the notebook as well.

   ```bash
   conda env create -f environment.yml
   conda activate ml_group31
   python -m ipykernel install --user --name ml_group31
   ```

3. Run all cells from the top. A full run takes about 25 minutes on a 16-core machine and longer on a laptop or a busy machine; section 8's search over boosting and the MLP takes the most. It writes two files: `submissions/ML_Group_31_Version05.csv`, the Kaggle submission, and `metrics.json`, the numbers the text prints.

## What the notebook does

Parts I to V follow the project brief's outline. Every choice is made on five time-ordered folds of the training purchases: each fold trains on earlier purchases and is validated on a later block, with a gap longer than 90 days in between, so no training label looks into the period it is scored on. The last year of the training file is held out and scored at the end.

| On the holdout year | F1 |
|---|---|
| Final model: logistic regression on the columns our feature selection keeps | 0.7815 |
| Predicting a repeat for every purchase | 0.7381 |
| The sample submission's rule | 0.7741 |

The notebook's last section, *The results in one place*, lists the main result of each section.

## AI use

See the *AI use* line under *Group Member Contribution* in the notebook.
