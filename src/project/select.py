"""Feature selection with class methods, run on fold-train only (contract C10, design note 3c).

Filter (Spearman collinearity + mutual-information rank) then RFECV with the homework
estimator on inner time-ordered folds. ``random_noise`` and a seeded ``shadow`` column enter the
candidate set as controls; retaining one raises (C10). Permutation importance is an interpretation
report, not a selection criterion.
"""

from __future__ import annotations

import logging
from collections import Counter
from collections.abc import Sequence
from functools import reduce
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_selection import RFECV, mutual_info_classif
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import make_scorer

from project.config import Settings
from project.model import LR_MAX_ITER, f1, inner_tau, make_pipeline
from project.split import inner_time_splitter

LOG = logging.getLogger(__name__)
CONTROLS = ("random_noise", "shadow")
INDICATOR = "missingindicator_"


def add_shadow(X: pd.DataFrame, settings: Settings) -> pd.DataFrame:  # noqa: N803
    """Return a copy of ``X`` with a seeded permutation ``shadow`` control column.

    The shadow permutes ``random_noise`` when present, else draws standard normal noise.

    Args:
        X: Feature matrix; not mutated.
        settings: Provides the seed.

    Returns:
        Copy of ``X`` with an extra ``shadow`` column.
    """
    rng = np.random.default_rng(settings.seed)
    base = X["random_noise"].to_numpy() if "random_noise" in X else rng.standard_normal(len(X))
    return X.assign(shadow=rng.permutation(base))


def _source_columns(names: Sequence[str], columns: Sequence[str]) -> list[str]:
    """Map transformed feature names back to the input column they came from."""
    by_length = sorted(columns, key=len, reverse=True)
    out = []
    for raw in names:
        name = raw.split("__", 1)[1]
        name = name.removeprefix(INDICATOR)
        out.append(next(c for c in by_length if name == c or name.startswith(c + "_")))
    return out


def _mi_by_source(z: np.ndarray, y: pd.Series, sources: list[str], seed: int) -> pd.Series:
    """Mutual information of each transformed column with ``y``, maxed per source column."""
    mi = mutual_info_classif(z, y.to_numpy(), random_state=seed)
    return pd.Series(mi, index=sources).groupby(level=0).max()


def _spearman_filter(X: pd.DataFrame, mi: pd.Series, cap: float) -> list[str]:  # noqa: N803
    """Greedy collinearity filter: walk columns by descending MI, skip any with |ρ| > cap."""
    numeric = [c for c in mi.sort_values(ascending=False).index if c in X and _is_num(X[c])]
    rho = X[numeric].corr(method="spearman").abs()
    kept: list[str] = []
    for col in numeric:
        if all(not rho.loc[col, k] > cap for k in kept):
            kept.append(col)
    return kept


def _is_num(s: pd.Series) -> bool:
    return bool(pd.api.types.is_numeric_dtype(s))


def _estimator_importance(est: object) -> np.ndarray:
    """Absolute standardised coefficient (linear) or ``feature_importances_`` (trees)."""
    if hasattr(est, "coef_"):
        return np.abs(np.asarray(est.coef_)).max(axis=0)
    return np.asarray(est.feature_importances_)


def _rfecv_support(
    z: np.ndarray, y: pd.Series, dates: pd.Series, settings: Settings
) -> tuple[np.ndarray, np.ndarray]:
    """RFECV with the homework estimator on inner time-ordered folds.

    Returns:
        The support mask and the final-refit importance of each supported column.
    """
    est = LogisticRegression(max_iter=LR_MAX_ITER, random_state=settings.seed)
    cv = inner_time_splitter(settings)
    rfecv = RFECV(est, step=1, cv=cv, scoring="f1", min_features_to_select=settings.min_retained)
    rfecv.fit(z, y.to_numpy(), groups=dates.to_numpy())
    return np.asarray(rfecv.support_), _estimator_importance(rfecv.estimator_)


def _above_noise_floor(importance: pd.Series) -> set[str]:
    """Sources whose importance strictly exceeds the larger importance of the controls.

    ``importance`` is indexed by source column (max over its transformed columns). Controls
    absent from the RFECV support set no floor; controls present fall by the same rule.
    """
    floor = importance.reindex(list(CONTROLS)).max()
    if pd.isna(floor):
        return set(importance.index)
    return set(importance.index[importance > floor])


def _candidates(x: pd.DataFrame, y: pd.Series, settings: Settings) -> tuple[np.ndarray, list[str]]:
    """Preprocess ``x`` (fit on these rows), rank by MI, filter collinear numerics.

    Args:
        x: Fold-train matrix including the controls.
        y: Fold-train target.
        settings: Spearman cap and seed.

    Returns:
        The transformed matrix restricted to surviving sources and the source of each column.
    """
    pre = make_pipeline(x, settings).named_steps["preprocess"]
    z = pre.fit_transform(x, y)
    sources = _source_columns(pre.get_feature_names_out(), list(x.columns))
    mi = _mi_by_source(z, y, sources, settings.seed)
    nominal = [c for c in x.columns if not _is_num(x[c])]
    keep = set(_spearman_filter(x, mi, settings.spearman_cap)) | set(nominal)
    cols = [i for i, s in enumerate(sources) if s in keep]
    return z[:, cols], [sources[i] for i in cols]


def select_with_importance(
    X_train: pd.DataFrame,  # noqa: N803
    y_train: pd.Series,
    dates_train: pd.Series,
    settings: Settings,
) -> tuple[list[str], pd.Series]:
    """Run the selection and also return the final-refit importance per supported source.

    Same steps as ``select_features``; the Series lets the C10 test assert that every retained
    column strictly exceeds both controls' importance in the fold.

    Args:
        X_train: Fold-train matrix, built with ``controls=True``.
        y_train: Fold-train target.
        dates_train: Fold-train dates (inner fold order).
        settings: Thresholds and seed.

    Returns:
        Retained input columns in ``X_train`` order, and the importance of every source that
        RFECV supported (max over a nominal source's one-hot dummies).

    Raises:
        ValueError: if a control is retained (C10 violated); defensive guard:
            ``_above_noise_floor`` keeps only sources strictly above the controls' max
            importance, so this branch is unreachable and is kept per docs/DESIGN.md.
    """
    x = add_shadow(X_train, settings) if "shadow" not in X_train else X_train
    z, sources = _candidates(x, y_train, settings)
    support, imp = _rfecv_support(z, y_train, dates_train, settings)
    kept_sources = [sources[i] for i in np.flatnonzero(support)]
    by_source = pd.Series(imp, index=kept_sources).groupby(level=0).max()
    chosen = _above_noise_floor(by_source)
    leaked = chosen & set(CONTROLS)
    if leaked:
        raise ValueError(
            f"select_features: RFECV retained control column(s) {sorted(leaked)} (C10)"
        )
    return [c for c in X_train.columns if c in chosen], by_source


def select_features(
    X_train: pd.DataFrame,  # noqa: N803
    y_train: pd.Series,
    dates_train: pd.Series,
    settings: Settings,
) -> list[str]:
    """Select predictor columns from fold-train data only (C10).

    Steps: add the ``shadow`` control; preprocess (fit on these rows); mutual information per
    source column; drop one of each numeric pair with |Spearman ρ| > ``spearman_cap``; RFECV on
    what remains; map the support back to source columns. A column stays only if RFECV ranks
    it above both controls; when a control survives RFECV, the tie-break is the final-refit
    |coefficient|, which must strictly exceed the controls' in the same fold. Aggregation: a
    nominal source's importance is the max |coefficient| over its one-hot dummies, which are
    not standardised, so many-level nominals are slightly favoured (docs/DESIGN.md).
    Complexity: O(p² n) for the correlation plus O(p · F · fit) for RFECV (p features, F folds).

    Args:
        X_train: Fold-train matrix, built with ``controls=True``.
        y_train: Fold-train target.
        dates_train: Fold-train dates (inner fold order).
        settings: Thresholds and seed.

    Returns:
        Retained input columns in ``X_train`` order.

    Raises:
        ValueError: if RFECV retains ``random_noise`` or ``shadow`` (C10 violated).
    """
    return select_with_importance(X_train, y_train, dates_train, settings)[0]


def consensus(sets: Sequence[Sequence[str]]) -> list[str]:
    """Columns retained in more than half of the outer folds, in first-seen order."""
    counts = Counter(c for s in sets for c in set(s))
    first_seen = dict.fromkeys(c for s in sets for c in s)
    return [c for c in first_seen if counts[c] * 2 > len(sets)]


def permutation_report(
    X: pd.DataFrame,  # noqa: N803
    y: pd.Series,
    splitter: object,
    groups: pd.Series,
    columns: Sequence[str],
    settings: Settings,
) -> pd.DataFrame:
    """Mean permutation importance (F1 drop) per column over the validation blocks.

    Interpretation only. The controls are scored alongside so the reader sees the noise floor.
    X must hold ``random_noise``; ``shadow`` is added here.

    Args:
        X: Matrix built with ``controls=True``.
        y: Target.
        splitter: Splitter with ``split(X, y, groups)``.
        groups: Splitter groups.
        columns: Retained columns (consensus set).
        settings: Seed and ``n_repeats``.

    Returns:
        Frame indexed by column with ``importance`` and ``std``, sorted descending.
    """
    full = add_shadow(X, settings)[[*columns, *CONTROLS]]
    parts = [
        _fold_importance(full, y, groups, tr, va, splitter, settings)
        for tr, va in splitter.split(full, y, groups=groups)
    ]
    folds = pd.concat(parts, axis=1)
    table = pd.DataFrame({"importance": folds.mean(axis=1), "std": folds.std(axis=1)})
    return table.sort_values("importance", ascending=False)


def _f1_at_tau(y_true: np.ndarray, y_prob: np.ndarray, tau: float) -> float:
    """F1 of class 1 when probabilities are cut at ``tau``."""
    return f1(y_true, (y_prob >= tau).astype(int))


def _fold_importance(
    full: pd.DataFrame,
    y: pd.Series,
    groups: pd.Series,
    tr: np.ndarray,
    va: np.ndarray,
    splitter: object,
    settings: Settings,
) -> pd.Series:
    """Permutation importance of one outer fold, scored at that fold's nested τ (3c)."""
    xtr = full.iloc[tr]
    tau = inner_tau(xtr, y.iloc[tr], groups.iloc[tr], settings, splitter)
    fitted = make_pipeline(full, settings).fit(xtr, y.iloc[tr])
    scorer = make_scorer(_f1_at_tau, response_method="predict_proba", tau=tau)
    res = permutation_importance(
        fitted,
        full.iloc[va],
        y.iloc[va],
        scoring=scorer,
        n_repeats=settings.n_repeats,
        random_state=settings.seed,
    )
    return pd.Series(res.importances_mean, index=full.columns)


def write_importance_report(table: pd.DataFrame, out: Path) -> None:
    """Write the permutation table to ``out`` as markdown."""
    lines = ["# Feature importance (interpretation only)", "", "| feature | importance | std |"]
    lines.append("|---|---|---|")
    cells = [table.index.to_series().astype(str), *(table[c].map("{:.4f}".format) for c in table)]
    lines += ("| " + reduce(lambda a, b: a + " | " + b, cells) + " |").tolist()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
