"""Algorithm comparison and tuning of the strongest model (design note 3c, the course brief).

Every algorithm runs inside the same C9 preprocessing pipeline and the same primary splitter
with nested τ. The per-fold feature sets are replayed from the logistic-regression run, which
chose them on fold-train rows only, so selection is not repeated per algorithm.

Run: ``python -m project.algorithms --data data/raw --out reports``
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, replace
from functools import reduce
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

from project.config import Settings
from project.model import (
    EstimatorFactory,
    OOFResult,
    Selector,
    baseline_f1,
    fit_fold,
    make_estimator,
    make_pipeline,
    oof_predict,
    pool_folds,
    with_aux,
)
from project.pipeline import Prepared, RunResult, prepare, primary_groups, run_oof
from project.split import inner_splitter, primary_splitter

LOG = logging.getLogger(__name__)
HOME_MODEL = "logistic_regression"  # design note 3c / L439: the homework model family
PREFIX = "estimator__"
RF_TREES = 300

ALGORITHMS: dict[str, Callable[[Settings], BaseEstimator]] = {
    "logistic_regression": make_estimator,
    "gaussian_nb": lambda s: GaussianNB(),
    "knn": lambda s: KNeighborsClassifier(),
    "decision_tree": lambda s: DecisionTreeClassifier(random_state=s.seed),
    "random_forest": lambda s: RandomForestClassifier(RF_TREES, n_jobs=-1, random_state=s.seed),
    "hist_gradient_boosting": lambda s: HistGradientBoostingClassifier(random_state=s.seed),
}
GRIDS: dict[str, dict[str, list[object]]] = {
    "logistic_regression": {"C": [0.01, 0.1, 1.0, 10.0]},
    "gaussian_nb": {"var_smoothing": [1e-9, 1e-7, 1e-5, 1e-3]},
    "knn": {"n_neighbors": [5, 15, 35, 75], "weights": ["uniform", "distance"]},
    "decision_tree": {"max_depth": [3, 5, 8], "min_samples_leaf": [5, 20, 50]},
    "random_forest": {"max_depth": [6, 12, None], "min_samples_leaf": [1, 5, 20]},
    "hist_gradient_boosting": {
        "learning_rate": [0.03, 0.1],
        "max_leaf_nodes": [8, 31],
        "l2_regularization": [0.0, 1.0],
    },
}


def factory_for(
    name: str, settings: Settings, params: dict[str, object] | None = None
) -> EstimatorFactory:
    """Return a zero-argument factory for algorithm ``name`` with optional parameter overrides.

    Args:
        name: Key of ``ALGORITHMS``.
        settings: Provides the seed.
        params: Estimator parameters applied with ``set_params``; None keeps the defaults.

    Returns:
        A callable that builds a fresh, unfitted estimator on every call.

    Raises:
        KeyError: when called, if ``name`` is not in ``ALGORITHMS``.
    """

    def build() -> BaseEstimator:
        return ALGORITHMS[name](settings).set_params(**(params or {}))

    return build


def replay_selector(selected: tuple[tuple[str, ...], ...]) -> Selector:
    """Selector returning the stored per-fold column sets in fold order (no refitting).

    Args:
        selected: One tuple of column names per fold, in fold order.

    Returns:
        A selector that yields the next stored column set on each call.
    """
    folds: Iterator[tuple[str, ...]] = iter(selected)

    def select(x: pd.DataFrame, y: pd.Series, dates: pd.Series) -> list[str]:
        return list(next(folds))

    return select


def compare(
    prep: Prepared, settings: Settings, selected: tuple[tuple[str, ...], ...]
) -> pd.DataFrame:
    """Pooled OOF F1, mean τ and wall time per algorithm on the primary splitter.

    Complexity: one nested OOF loop per algorithm, O(folds · (inner + 1) · fit).

    Args:
        prep: Prepared matrices and dates.
        settings: Seed and splitter choice.
        selected: Per-fold column sets replayed instead of reselecting.

    Returns:
        Frame indexed by algorithm with ``oof_f1``, ``baseline_f1``, ``mean_tau``, ``seconds``.
    """
    groups = primary_groups(prep, settings)
    rows = []
    for name in ALGORITHMS:
        start = time.perf_counter()
        res = oof_predict(
            prep.x,
            prep.y,
            primary_splitter(settings),
            groups,
            prep.dates,
            settings,
            replay_selector(selected),
            factory_for(name, settings),
        )
        rows.append(
            {
                "algorithm": name,
                "oof_f1": round(res.f1, 4),
                "baseline_f1": round(baseline_f1(prep.y.to_numpy()[~np.isnan(res.proba)]), 4),
                "mean_tau": round(float(np.mean(res.thresholds)), 2),
                "seconds": round(time.perf_counter() - start, 1),
            }
        )
        LOG.info("compare: %s", rows[-1])
    return pd.DataFrame(rows).set_index("algorithm")


def _search(
    name: str,
    x: pd.DataFrame,
    y: pd.Series,
    groups: pd.Series,
    settings: Settings,
    outer: object,
    selected: list[str],
) -> tuple[dict[str, object], float]:
    """GridSearchCV (ROC AUC, threshold-free) on the inner splitter of ``outer``.

    ``x`` holds the ``selected`` columns plus the first-buyer flag (``with_aux``, C4c).
    """
    grid = {PREFIX + k: v for k, v in GRIDS[name].items()}
    pipe = make_pipeline(x, settings, ALGORITHMS[name](settings), selected)
    cv = inner_splitter(outer, settings)
    search = GridSearchCV(pipe, grid, cv=cv, scoring="roc_auc", refit=False)
    search.fit(x, y, groups=groups)
    best = {k.removeprefix(PREFIX): v for k, v in search.best_params_.items()}
    return best, float(search.best_score_)


def tune(
    name: str, prep: Prepared, settings: Settings, features: list[str]
) -> tuple[dict[str, object], float]:
    """Grid search for the final fit: all training rows, inner (time-ordered) folds.

    Complexity: O(|grid| · F · fit) for F inner folds.

    Args:
        name: Key of ``ALGORITHMS``.
        prep: Prepared matrices and dates.
        settings: Seed and splitter choice.
        features: Consensus columns to tune on.

    Returns:
        Best parameters (without the pipeline prefix) and their mean inner-fold ROC AUC.
    """
    groups = primary_groups(prep, settings)
    x = with_aux(prep.x, features)
    return _search(name, x, prep.y, groups, settings, primary_splitter(settings), features)


def nested_tuned_oof(
    name: str, prep: Prepared, settings: Settings, selected: tuple[tuple[str, ...], ...]
) -> OOFResult:
    """Nested OOF F1 with tuning: per outer fold the grid is searched on that fold's train rows.

    The search uses the inner splitter of the outer fold, so the validation block never
    influences the parameters (T04 slide 21). Complexity: O(K · |grid| · F · fit) for K outer folds.

    Args:
        name: Key of ``ALGORITHMS``.
        prep: Prepared matrices and dates.
        settings: Seed and splitter choice.
        selected: Per-fold column sets from the selection run.

    Returns:
        An ``OOFResult`` whose F1 is pooled over the validated rows; ``fold_params`` holds
        the parameters chosen in each outer fold.
    """
    outer = primary_splitter(settings)
    groups = primary_groups(prep, settings)
    vas, folds, chosen = [], [], []
    for k, (tr, va) in enumerate(outer.split(prep.x, prep.y, groups=groups)):
        cols = list(selected[k])
        xtr, ytr, gtr = with_aux(prep.x.iloc[tr], cols), prep.y.iloc[tr], groups.iloc[tr]
        best, _ = _search(name, xtr, ytr, gtr, settings, outer, cols)
        factory = factory_for(name, settings, best)
        folds.append(fit_fold(prep.x, prep.y, groups, (tr, va), outer, settings, cols, factory))
        vas.append(va)
        chosen.append(best)
    pooled = pool_folds(prep.y, prep.dates, outer, vas, folds)
    return replace(pooled, fold_params=tuple(chosen))


@dataclass(frozen=True)
class Tuned:
    """One algorithm after the grid search: parameters, inner-fold ROC AUC, nested OOF F1."""

    name: str
    params: dict[str, object]
    cv_auc: float
    f1: float
    fold_params: tuple[dict[str, object], ...] = ()


def tune_report(name: str, prep: Prepared, settings: Settings, base: RunResult) -> Tuned:
    """Grid search for the final fit plus the nested OOF F1 of algorithm ``name``.

    Args:
        name: Algorithm key.
        prep: Prepared matrices.
        settings: Seed, tables and splitter parameters.
        base: Baseline run providing the features and per-fold selections.

    Returns:
        The best parameters, their inner-fold ROC AUC and the nested OOF F1.
    """
    best, cv_auc = tune(name, prep, settings, base.features)
    nested = nested_tuned_oof(name, prep, settings, base.primary.selected)
    return Tuned(name, best, cv_auc, nested.f1, nested.fold_params)


def write_outputs(table: pd.DataFrame, strongest: Tuned, home: Tuned, out_dir: Path) -> None:
    """Write ``models.md`` (reports both) and ``models.json`` (``home``, read by ``predict``).

    ``strongest`` is the best row of the comparison, a reported line only; ``home`` is the
    homework model (docs/DESIGN.md L439: the 3c logistic regression with the nested-grid ``C``).

    Args:
        table: Comparison table indexed by algorithm.
        strongest: Best comparison row, tuned.
        home: The homework model, tuned.
        out_dir: Existing directory receiving both files.
    """
    lines = ["# Algorithm comparison (primary splitter, nested τ)", ""]
    lines += ["| algorithm | oof_f1 | baseline_f1 | mean_tau | seconds |", "|---|---|---|---|---|"]
    fmt = {"oof_f1": "{:.4f}", "baseline_f1": "{:.4f}", "mean_tau": "{:.2f}", "seconds": "{:.1f}"}
    cells = [table.index.to_series().astype(str), *(table[c].map(fmt[c].format) for c in table)]
    lines += ("| " + reduce(lambda a, b: a + " | " + b, cells) + " |").tolist()
    for label, t in (("Strongest by OOF F1 (reported only)", strongest), ("Homework model", home)):
        lines += [
            "",
            f"{label}: `{t.name}`; final grid search (ROC AUC, inner folds): {t.params}",
            f"- best inner-fold ROC AUC: {t.cv_auc:.4f}",
            f"- nested OOF F1 (grid searched inside each outer fold): {t.f1:.4f}",
        ]
        if t.fold_params:
            lines.append(f"- parameters chosen per outer fold: {list(t.fold_params)}")
    (out_dir / "models.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    payload = {"name": home.name, "params": home.params}
    (out_dir / "models.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def load_factory(path: Path, settings: Settings) -> EstimatorFactory:
    """Factory for the tuned model stored by ``write_outputs``.

    Args:
        path: ``models.json`` written by ``write_outputs``.
        settings: Provides the seed.

    Returns:
        A zero-argument factory for the stored algorithm with its tuned parameters.

    Raises:
        KeyError: if the stored algorithm name is unknown.
    """
    spec = json.loads(path.read_text(encoding="utf-8"))
    return factory_for(spec["name"], settings, spec["params"])


def run(data_dir: Path, out_dir: Path, settings: Settings) -> pd.DataFrame:
    """Compare all algorithms, tune the strongest (reported) and the homework LR (persisted).

    Args:
        data_dir: Directory holding the raw files.
        out_dir: Directory for ``models.md`` and ``models.json``; created if missing.
        settings: Seed, tables and splitter parameters.

    Returns:
        The comparison table indexed by algorithm.
    """
    prep = prepare(data_dir, settings)
    base = run_oof(prep, settings, with_secondary=False)
    table = compare(prep, settings, base.primary.selected)
    name = str(table["oof_f1"].idxmax())
    home = tune_report(HOME_MODEL, prep, settings, base)
    strongest = home if name == HOME_MODEL else tune_report(name, prep, settings, base)
    out_dir.mkdir(parents=True, exist_ok=True)
    write_outputs(table, strongest, home, out_dir)
    LOG.info("measured: strongest = %s, nested tuned oof_f1 = %.4f", name, strongest.f1)
    LOG.info(
        "measured: homework %s %s, nested tuned oof_f1 = %.4f", home.name, home.params, home.f1
    )
    return table


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    settings = Settings()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=settings.raw_dir)
    parser.add_argument("--out", type=Path, default=settings.reports_dir)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    run(args.data, args.out, settings)
    return 0


if __name__ == "__main__" and "ipykernel" not in sys.modules:  # skipped when inlined
    raise SystemExit(main())
