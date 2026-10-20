"""Preprocessing pipeline, metric and nested out-of-fold evaluation (contract C9, C11, C12)."""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterable
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from project.config import Settings
from project.split import inner_splitter

LOG = logging.getLogger(__name__)
LR_MAX_ITER = 2000
CONTROL_COLUMNS = ("random_noise", "shadow")  # unskewed controls: identity branch (design note 3b)
TAU_GRID = np.round(np.arange(0.01, 1.0, 0.01), 2)
Selector = Callable[[pd.DataFrame, pd.Series, pd.Series], list[str]]
EstimatorFactory = Callable[[], BaseEstimator]


@dataclass(frozen=True)
class OOFResult:
    """Pooled out-of-fold output; arrays have one entry per input row.

    ``proba`` and ``pred`` are NaN where a row was never validated (block 0 of a time split).
    ``pred_share`` is the predicted-positive share of each fold's validation rows.
    """

    proba: np.ndarray
    pred: np.ndarray
    thresholds: tuple[float, ...]
    f1: float
    selected: tuple[tuple[str, ...], ...]
    pred_share: tuple[float, ...] = ()


def f1(y_true: Iterable[int], y_pred: Iterable[int]) -> float:
    """F1 on class 1 with hard labels (C11)."""
    return float(f1_score(y_true, y_pred, pos_label=1, average="binary", zero_division=0))


def baseline_f1(y: Iterable[int]) -> float:
    """Constant-positive baseline $F_1 = 2p / (1 + p)$ with $p$ the positive rate (C11)."""
    p = float(np.mean(np.asarray(list(y))))
    return 2 * p / (1 + p)


def _log1p_checked(z: np.ndarray) -> np.ndarray:
    """log1p that refuses negatives: cleaning must have made every value >= 0 or NaN (design note 3b)."""
    if np.nanmin(z, initial=0.0) < 0:
        raise ValueError("log1p branch received a negative value outside the C4 columns")
    return np.log1p(z)


def _imputer() -> SimpleImputer:
    return SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)


def _numeric_branches() -> tuple[Pipeline, Pipeline]:
    """Numeric branch (impute, checked log1p, scale) and its identity twin without the log1p."""
    log1p = FunctionTransformer(_log1p_checked, feature_names_out="one-to-one")
    num = Pipeline([("impute", _imputer()), ("log1p", log1p), ("scale", StandardScaler())])
    num_id = Pipeline([("impute", _imputer()), ("scale", StandardScaler())])
    return num, num_id


def _nominal_branch(settings: Settings) -> Pipeline:
    """Constant ``"missing"`` imputer, then one-hot grouping rare and unseen levels."""
    onehot = OneHotEncoder(
        handle_unknown="infrequent_if_exist",
        min_frequency=settings.min_frequency,
        sparse_output=False,
    )
    impute = SimpleImputer(strategy="constant", fill_value="missing")
    return Pipeline([("impute", impute), ("onehot", onehot)])


def make_pipeline(
    X: pd.DataFrame,  # noqa: N803
    settings: Settings,
    estimator: BaseEstimator | None = None,
) -> Pipeline:
    """Build the C9 pipeline: ``preprocess`` (fit on fold-train only) then the estimator.

    Numeric branch: median impute (+ indicator) -> checked ``log1p`` -> scale; the
    ``identity_columns`` skip the ``log1p``; nominal columns take a constant ``"missing"``
    imputer and a one-hot encoder that groups rare and unseen levels (no NaN, fixed width).

    Args:
        X: Model matrix; only its column names and dtypes are read.
        settings: Provides ``identity_columns``, ``min_frequency`` and the seed.
        estimator: Final estimator; default L2 logistic regression (design note 3c).

    Returns:
        An unfitted ``Pipeline``.
    """
    nominal = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]
    skip_log = (*settings.identity_columns, *CONTROL_COLUMNS)  # 3b: no log1p on unskewed/control
    ident = [c for c in skip_log if c in X.columns]
    numeric = [c for c in X.columns if c not in nominal and c not in ident]
    num, num_id = _numeric_branches()
    cat = _nominal_branch(settings)
    preprocess = ColumnTransformer(
        [("num", num, numeric), ("num_id", num_id, ident), ("cat", cat, nominal)],
        sparse_threshold=0.0,
    )
    est = estimator
    if est is None:  # not `or`: ensembles define __len__ and are falsy before fitting
        est = LogisticRegression(max_iter=LR_MAX_ITER, random_state=settings.seed)
    return Pipeline([("preprocess", preprocess), ("estimator", est)])


def tune_threshold(p_train: np.ndarray, y_train: np.ndarray) -> float:
    """Return the τ in (0, 1) that maximises F1 on the given out-of-fold probabilities (C12).

    Ties are broken by the median maximiser. O(|grid| · n).

    Args:
        p_train: Probabilities of class 1 from inner out-of-fold predictions on fold-train.
        y_train: Matching labels.

    Returns:
        The chosen threshold.
    """
    y = np.asarray(y_train)
    scores = np.array([f1(y, (p_train >= t).astype(int)) for t in TAU_GRID])
    best = TAU_GRID[scores >= scores.max() - 1e-12]
    return float(best[len(best) // 2])


def inner_tau(
    X: pd.DataFrame,  # noqa: N803
    y: pd.Series,
    groups: pd.Series,
    settings: Settings,
    outer: object,
    factory: EstimatorFactory | None = None,
) -> float:
    """Nested threshold: fit on inner-train, predict inner-validation, tune τ (fold-train only).

    Args:
        X: Fold-train feature matrix.
        y: Fold-train target.
        groups: Fold-train customer ids for group-aware inner splitting.
        settings: Thresholds and seed.
        outer: The outer splitter, from which the inner splitter is derived.
        factory: Optional estimator factory; the default estimator when ``None``.

    Returns:
        The cut-off threshold τ maximising F1 on the pooled inner-validation predictions.
    """
    probas, labels = [], []
    for itr, iva in inner_splitter(outer, settings).split(X, y, groups=groups):
        pipe = make_pipeline(X, settings, factory() if factory else None)
        pipe.fit(X.iloc[itr], y.iloc[itr])
        probas.append(pipe.predict_proba(X.iloc[iva])[:, 1])
        labels.append(y.iloc[iva].to_numpy())
    return tune_threshold(np.concatenate(probas), np.concatenate(labels))


def fold_fit_predict(
    xtr: pd.DataFrame,
    ytr: pd.Series,
    gtr: pd.Series,
    xva: pd.DataFrame,
    settings: Settings,
    outer: object,
    factory: EstimatorFactory | None = None,
) -> tuple[np.ndarray, float]:
    """Nested τ on fold-train, refit on all fold-train rows; return validation proba and τ."""
    tau = inner_tau(xtr, ytr, gtr, settings, outer, factory)
    fitted = make_pipeline(xtr, settings, factory() if factory else None)
    fitted.fit(xtr, ytr)
    return fitted.predict_proba(xva)[:, 1], tau


def _outer_fold(
    X: pd.DataFrame,  # noqa: N803
    y: pd.Series,
    groups: pd.Series,
    dates: pd.Series,
    rows: tuple[np.ndarray, np.ndarray],
    splitter: object,
    settings: Settings,
    selector: Selector | None,
    factory: EstimatorFactory | None,
) -> tuple[list[str], np.ndarray, float]:
    """One outer fold: select on train, nested τ, refit; return columns, validation proba, τ."""
    tr, va = rows
    cols = list(selector(X.iloc[tr], y.iloc[tr], dates.iloc[tr])) if selector else list(X)
    xtr, xva = X.iloc[tr][cols], X.iloc[va][cols]
    p, tau = fold_fit_predict(xtr, y.iloc[tr], groups.iloc[tr], xva, settings, splitter, factory)
    return cols, p, tau


def oof_predict(
    X: pd.DataFrame,  # noqa: N803
    y: pd.Series,
    splitter: object,
    groups: pd.Series,
    dates: pd.Series,
    settings: Settings,
    selector: Selector | None = None,
    factory: EstimatorFactory | None = None,
) -> OOFResult:
    """Pooled out-of-fold probabilities, per-fold nested τ and F1 (C11, C12).

    Args:
        X: Model matrix, positional with ``y``, ``groups`` and ``dates``.
        y: Binary target.
        splitter: Object with ``split(X, y, groups)`` (``TimeBlockSplit`` or ``GroupKFold``).
        groups: Splitter groups (dates for the time split, customer ids for GroupKFold).
        dates: Row dates, passed to the selector.
        settings: Seed and tables.
        selector: ``(X_train, y_train, dates_train) -> columns`` or None.
        factory: Zero-argument callable returning a fresh estimator; None = logistic regression.

    Returns:
        An ``OOFResult``; F1 is pooled over validated rows only.
    """
    proba = np.full(len(X), np.nan)
    pred = np.full(len(X), np.nan)
    taus, chosen, shares = [], [], []  # per outer fold: τ, column set, predicted-positive share
    for tr, va in splitter.split(X, y, groups=groups):
        cols, p, tau = _outer_fold(
            X, y, groups, dates, (tr, va), splitter, settings, selector, factory
        )
        proba[va], pred[va] = p, (p >= tau).astype(int)
        taus.append(tau)
        chosen.append(tuple(cols))
        shares.append(float(pred[va].mean()))
    seen = ~np.isnan(proba)
    score = f1(y.to_numpy()[seen], pred[seen].astype(int))
    return OOFResult(proba, pred, tuple(taus), score, tuple(chosen), tuple(shares))
