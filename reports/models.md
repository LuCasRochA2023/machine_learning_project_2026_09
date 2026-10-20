# Algorithm comparison (primary splitter, nested τ)

| algorithm | oof_f1 | baseline_f1 | mean_tau | seconds |
|---|---|---|---|---|
| logistic_regression | 0.7404 | 0.7215 | 0.33 | 2.1 |
| gaussian_nb | 0.7288 | 0.7215 | 0.28 | 1.6 |
| knn | 0.7294 | 0.7215 | 0.23 | 4.5 |
| decision_tree | 0.6496 | 0.7215 | 0.41 | 2.0 |
| random_forest | 0.7402 | 0.7215 | 0.30 | 13.9 |
| hist_gradient_boosting | 0.7282 | 0.7215 | 0.22 | 18.0 |

Strongest by OOF F1 (reported only): `logistic_regression`; final grid search (ROC AUC, inner folds): {'C': 0.1}
- best inner-fold ROC AUC: 0.7824
- nested OOF F1 (grid searched inside each outer fold): 0.7483
- parameters chosen per outer fold: [{'C': 0.1}, {'C': 0.01}, {'C': 1.0}, {'C': 0.1}, {'C': 0.01}]

Homework model: `logistic_regression`; final grid search (ROC AUC, inner folds): {'C': 0.1}
- best inner-fold ROC AUC: 0.7824
- nested OOF F1 (grid searched inside each outer fold): 0.7483
- parameters chosen per outer fold: [{'C': 0.1}, {'C': 0.01}, {'C': 1.0}, {'C': 0.1}, {'C': 0.01}]
