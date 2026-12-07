# Machine Learning Project 

## Data Science with Advanced Analytics 

### Authors

- Lucas Carvalho da Rocha: 20260526
- Saad Dennoun: 20260529
- Lucas Monteiro Tobias 20260614
- Leo Abert: 20260574

### What is where

This branch adds `Group31_RepeatPurchase.ipynb`, `preprocessing.py` and `tests/` and extends this README; every other file is as on `main`.

| Path | What it is for |
|---|---|
| `Group31_RepeatPurchase.ipynb` | The final group notebook, saved with its outputs |
| `preprocessing.py` | The course practicals' file of weeks 6 to 10, unchanged: `FoldPreprocessor`, `PreparedEstimator` and `CachedSearchCV`, which the notebook imports |
| `tests/` | Tests of the final notebook's code |
| `tests/test_cleaning.py` | Tests of `year_spend()`, section 2 |
| `tests/test_predict_new.py` | Tests of `predict_new()`, part V |
| `tests/test_benchmark.py` | Tests of the benchmark, recipe and feature selection, sections 6 and 7 |
| `tests/test_course_folds.py` | Tests that every search with the course's classes runs on the purged time folds, never on random folds |
| `tests/test_tested_elements.py` | Tests of `short_gap_share()`, part IV's tested elements |
| `notebooks/` | The team's working notebooks and their files |
| `notebooks/data.ipynb` | Cleans `clientes.csv` and writes `data/customers_cleaned.csv` |
| `notebooks/exploration_train.ipynb` | Task 1's exploratory analysis of `train.csv` |
| `notebooks/project.ipynb` | A purchase-prediction pipeline, from cleaning to a final model and `submission.csv` |
| `notebooks/preprocessing.py` | `FoldPreprocessor`, imported by `project.ipynb`: a preprocessing recipe fitted inside each training fold |
| `notebooks/submission.csv` | `project.ipynb`'s predictions for `test.csv`, in Kaggle's format |
| `summary_variable.txt` | Notes on `train.csv`: the target, each variable and possible features |
| `environment.yml` | The team's conda environment, `ml_project` |
| `.gitignore` | Keeps data, Python environments, caches and model files out of git |
| `README.md` | This file |

### Reading the notebook

`Group31_RepeatPurchase.ipynb` is saved with its outputs, so GitHub shows them without a run. After the title, the contribution table, the abstract and the setup, parts I to V follow the project brief's outline; the last section, *The results in one place*, lists the main results of sections 8 to 12.

### Running the notebook

1. **Data:** put the competition's `train.csv`, `test.csv`, `clientes.csv` and `sample_submission.csv` in `data/raw/`. Git ignores `data/`, so they stay local.
2. **Environment:** `environment.yml` lacks packages the notebook needs: scikit-learn, SciPy, Matplotlib and tqdm, which it imports, and Jinja2, which pandas needs for the styled table in part II. `preprocessing.py` also imports category-encoders and joblib. The tests also need pytest. The saved outputs come from Python 3.13.5.
3. **Order:** run all cells from the top. Paths are relative to the notebook's folder, the repository root, where `preprocessing.py` must stay. A full run took about 20 minutes on Leo's laptop and writes `submissions/ML_Group_31_Version05.csv`, the Kaggle submission, and `metrics.json`, the values the text prints; `.gitignore` covers neither.

### Tests

The tests read the code from the notebook's cells and build their own small data, so they need neither the data files nor a run of the notebook, but the notebook must keep its name and place. From the repository root:

```bash
python -m pytest tests
```

All 66 tests pass in the environment that produced the saved outputs.

- `tests/test_cleaning.py`, 8 tests: `year_spend()` rebuilds `spend_365d` from the customer's purchases of the year before; they check the window's edges, later and same-day purchases, other customers, years only partly on file, missing amounts, rounding, and that the label never changes the sum.
- `tests/test_predict_new.py`, 5 tests: `predict_new()` keeps `sample_submission.csv`'s ID order, predicts 1 for a probability at the cutoff, and refuses differing IDs or a missing probability.
- `tests/test_benchmark.py`, 35 tests: on synthetic time-ordered data, no step reads a label after its fold's training rows; the inner folds, cutoffs and recipe steps work as designed; summaries and fold comparisons match hand calculations.
- `tests/test_course_folds.py`, 14 tests: no cell calls the course file's own splitter, `outer_splitter`, sets calibration on `PreparedEstimator` or gives `CachedSearchCV` folds other than the purged time folds, and no estimator turns on early stopping.
- `tests/test_tested_elements.py`, 4 tests: `short_gap_share()` counts only gaps before each purchase, never a same-day purchase as an earlier one, leaves out a gap across an undated purchase, counts a gap of exactly the horizon as short, and keeps customers apart.

### Status

- Nothing on this branch is merged into `main` yet.
- The contribution table under *Group Member Contribution* holds a draft of each member's parts for the team to confirm or change; the shares stay blank until the team agrees them.
- The notebook's first cell holds no repository URL yet; it comes later.

**AI use:** see the *AI use* line under *Group Member Contribution* in the notebook.
