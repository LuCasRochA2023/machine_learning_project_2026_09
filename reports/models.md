# Algorithm comparison (primary splitter, nested τ)

| algorithm | oof_f1 | baseline_f1 | mean_tau | seconds |
|---|---|---|---|---|
| logistic_regression | 0.7437 | 0.7211 | 0.31 | 5.0 |
| gaussian_nb | 0.6730 | 0.7211 | 0.01 | 2.9 |
| knn | 0.7281 | 0.7211 | 0.27 | 7.7 |
| decision_tree | 0.6557 | 0.7211 | 0.37 | 2.9 |
| random_forest | 0.7377 | 0.7211 | 0.34 | 17.7 |
| hist_gradient_boosting | 0.7372 | 0.7211 | 0.22 | 28.1 |

Strongest by OOF F1: `logistic_regression`; final grid search (ROC AUC, inner folds): {'C': 0.1}
- best inner-fold ROC AUC: 0.7931
- nested OOF F1 (grid searched inside each outer fold): 0.7472
