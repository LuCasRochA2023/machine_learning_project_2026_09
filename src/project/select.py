"""Feature selection with class methods, run on fold-train only (contract C10, design note 3c).

Filter (Spearman collinearity + mutual-information rank) then RFECV with the homework
estimator on inner time-ordered folds. ``random_noise`` and a seeded ``shadow`` column enter the
candidate set as controls; retaining one raises (C10). Permutation importance is an interpretation
report, not a selection criterion.
"""

from __future__ import annotations

import logging
from collections import Counter
from collections.abc import Iterator, Sequence
from functools import reduce
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import mutual_info_classif
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import get_scorer, make_scorer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from project.config import Settings
from project.model import (
    CONTROL_COLUMNS,
    INDICATOR,
    f1,
    inner_tau,
    make_estimator,
    make_pipeline,
    with_aux,
)
from project.split import inner_time_splitter

LOG = logging.getLogger(__name__)
CONTROLS = CONTROL_COLUMNS
SELECTION_SCORING = "average_precision"  # threshold-free: no tau inside the selection (C10)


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


def discrete_mask(names: Sequence[str]) -> np.ndarray:
    """True on one-hot (``cat__``) and missing-indicator columns, the discrete features (C16).

    Args:
        names: Transformed column names.

    Returns:
        Boolean mask, True on discrete columns.
    """
    return np.array([n.startswith("cat__") or INDICATOR in n for n in names], dtype=bool)


def mi_by_source(
    z: np.ndarray, y: pd.Series, sources: Sequence[str], seed: int, discrete: np.ndarray
) -> pd.Series:
    """Mutual information of each transformed column with ``y``, maxed per source column.

    Args:
        z: Transformed matrix.
        y: Target.
        sources: Source column of each column of ``z``.
        seed: Seed for the continuous estimator.
        discrete: Boolean mask passed as ``discrete_features`` (C16).

    Returns:
        MI indexed by source.
    """
    z = np.array(z, dtype=float, copy=True)
    # MI is relabel-invariant; scaled indicators -> integer codes
    for i in np.flatnonzero(discrete):
        z[:, i] = np.unique(z[:, i], return_inverse=True)[1]
    mi = mutual_info_classif(z, y.to_numpy(), discrete_features=discrete, random_state=seed)
    return pd.Series(mi, index=list(sources)).groupby(level=0).max()


def selection_preprocess(X: pd.DataFrame, settings: Settings) -> ColumnTransformer:  # noqa: N803
    """The C9 preprocess with the one-hot block standardised too (selection time only).

    Unscaled dummies would make coefficients of different sources incomparable, so the per-source
    importance needs one scale (C10). The deployed pipeline is unchanged. Unfitted.

    Args:
        X: Frame the preprocess is built for.
        settings: Seed and tables.

    Returns:
        The unfitted column transformer with a standardised one-hot block.
    """
    pre = make_pipeline(X, settings).named_steps["preprocess"]
    cat = dict((n, t) for n, t, _ in pre.transformers)["cat"]
    scaled = Pipeline([*cat.steps, ("scale", StandardScaler())])
    return pre.set_params(cat=scaled)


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


def _source_rms(coef: np.ndarray, col_sources: Sequence[str]) -> pd.Series:
    """Root mean square of |coef| over each source's transformed columns (one scale, C10)."""
    return (
        pd.Series(np.asarray(coef) ** 2, index=list(col_sources)).groupby(level=0).mean()
    ) ** 0.5


def _rfe_path(
    z: np.ndarray, y: np.ndarray, col_sources: Sequence[str], settings: Settings
) -> Iterator[tuple[list[str], np.ndarray, LogisticRegression, pd.Series]]:
    """Recursive elimination, one source per step, down to ``settings.min_retained`` sources.

    Yields ``(active sources, column mask, fitted estimator, RMS per active source)`` for every
    retained count, largest first. The weakest source (lowest RMS, first on ties) leaves next.
    O(p) logistic fits for p sources.
    """
    cols = np.asarray(col_sources)
    active = list(dict.fromkeys(col_sources))
    while True:
        mask = np.isin(cols, active)
        est = make_estimator(settings)
        est.fit(z[:, mask], y)
        rms = _source_rms(est.coef_[0], cols[mask]).reindex(active)
        yield list(active), mask, est, rms
        if len(active) <= settings.min_retained:
            return
        active.remove(rms.idxmin())


def _filtered_fit(
    x: pd.DataFrame, y: pd.Series, settings: Settings
) -> tuple[ColumnTransformer, np.ndarray, np.ndarray, np.ndarray]:
    """Fit the selection preprocess once on ``x``, rank by MI and filter collinear numerics.

    One preprocess fit serves the filter and the RFE: the preprocess is column-wise, so masking
    its output to the surviving sources equals fitting it on those sources (C9, C10). MI of the
    standardised dummies is taken on integer codes (``mi_by_source``), i.e. on the 0/1 values.

    Returns:
        The fitted preprocess, the transformed matrix restricted to surviving sources, the source
        of each of its columns and the column mask. Controls always survive; nominals are never
        filtered.
    """
    pre = selection_preprocess(x, settings)
    z = pre.fit_transform(x, y)
    names = list(pre.get_feature_names_out())
    sources = np.asarray(_source_columns(names, list(x.columns)))
    mi = mi_by_source(z, y, sources, settings.seed, discrete_mask(names))
    nominal = [c for c in x.columns if not _is_num(x[c])]
    keep = set(_spearman_filter(x, mi, settings.spearman_cap)) | set(nominal) | set(CONTROLS)
    mask = np.isin(sources, [c for c in x.columns if c in keep])
    return pre, z[:, mask], sources[mask], mask


def rfecv_curve(x: pd.DataFrame, y: pd.Series, dates: pd.Series, settings: Settings) -> pd.Series:
    """Mean inner-valid ``average_precision`` at every retained-source count (C10).

    Per inner fold the selection preprocess, the MI rank and the Spearman filter are fitted on
    the inner-train rows only, the RFE path is run on the survivors and each state is scored on
    the inner-valid rows. Folds whose filter leaves fewer sources have no score at large counts;
    the mean skips them. O(F · p) logistic fits.

    Args:
        x: Training matrix.
        y: Binary target.
        dates: Row dates for the inner time splitter.
        settings: Seed, tables and splitter parameters.

    Returns:
        The mean score indexed by retained count, ascending.

    Raises:
        ValueError: if the inner splitter yields no fold.
    """
    scorer = get_scorer(SELECTION_SCORING)
    scores: list[dict[int, float]] = []
    for tr, va in inner_time_splitter(settings).split(x, y, groups=dates):
        pre, z_tr, sources, mask = _filtered_fit(x.iloc[tr], y.iloc[tr], settings)
        z_va = pre.transform(x.iloc[va])[:, mask]
        path = _rfe_path(z_tr, y.iloc[tr].to_numpy(), sources, settings)
        scores.append({len(a): scorer(e, z_va[:, m], y.iloc[va].to_numpy()) for a, m, e, _ in path})
    if not scores:
        raise ValueError("rfecv_curve: the inner splitter yielded no fold (outer gate violated)")
    return pd.DataFrame(scores).mean(axis=0).sort_index()


def _above_noise_floor(importance: pd.Series) -> set[str]:
    """Sources whose importance strictly exceeds the larger importance of the controls.

    ``importance`` is indexed by source column (RMS of |coef| over its transformed columns).
    Without any control in the table there is no floor; present controls fall by the same rule.
    """
    floor = importance.reindex(list(CONTROLS)).max()
    if pd.isna(floor):
        return set(importance.index)
    return set(importance.index[importance > floor])


def _final_importance(
    x: pd.DataFrame, y: pd.Series, n_star: int, settings: Settings
) -> tuple[list[str], pd.Series]:
    """Filter and final RFE to ``n_star`` sources on the whole fold-train, then one RMS per source.

    The only preprocess fit on all fold-train rows (the curve fits per inner fold). One logistic
    fit on the retained sources plus both controls gives the importance and the floor on a single
    scale; the controls are added if the elimination already dropped them.

    Returns:
        The sources RFE retained and the RMS Series (retained sources plus present controls).
    """
    _, z, col_sources, _ = _filtered_fit(x, y, settings)
    path = _rfe_path(z, y.to_numpy(), col_sources, settings)
    active = next(a for a, _, _, _ in path if len(a) <= n_star)
    wanted = [*active, *[c for c in CONTROLS if c in col_sources and c not in active]]
    mask = np.isin(col_sources, wanted)
    est = make_estimator(settings)
    est.fit(z[:, mask], y.to_numpy())
    return active, _source_rms(est.coef_[0], col_sources[mask])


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
        Retained input columns in ``X_train`` order, and the RMS of |coef| of every source the
        final RFE kept plus the controls (one entry per source).

    Raises:
        ValueError: if a control is retained (C10 violated); defensive guard:
            ``_above_noise_floor`` keeps only sources strictly above the controls' max
            importance, so this branch is unreachable and is kept as a guard (docs/DESIGN.md, C10).
    """
    x = add_shadow(X_train, settings) if "shadow" not in X_train else X_train
    curve = rfecv_curve(x, y_train, dates_train, settings)
    n_star = int(curve.idxmax())
    LOG.info("select: n* = %d of %d sources (AP %.4f)", n_star, x.shape[1], curve.max())
    active, by_source = _final_importance(x, y_train, n_star, settings)
    chosen = _above_noise_floor(by_source) & set(active)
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

    Steps: add the ``shadow`` control; filter (MI with ``discrete_features``, then drop one of each
    numeric pair with |Spearman ρ| > ``spearman_cap``); hand-rolled RFECV (``rfecv_curve``): the
    selection preprocess is refitted on every inner-train, ``average_precision`` scores the
    inner-valid rows at every retained count and n* is the argmax of the mean curve; final RFE to
    n* on the whole fold-train. A source stays only if its RMS of |coef| over its standardised
    columns exceeds the larger control RMS in the same fold (one scale, never a max over dummies).
    Complexity: O(p² n) for the correlation plus O(F · p) logistic fits (p sources, F inner folds).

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
    """Columns retained in more than half of the outer folds, in first-seen order.

    Args:
        sets: Retained columns of each outer fold.

    Returns:
        The columns present in a strict majority of the sets.
    """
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
    cols = [*columns, *CONTROLS]
    full = with_aux(add_shadow(X, settings), cols)
    parts = [
        _fold_importance(full, y, groups, tr, va, splitter, settings, cols)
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
    cols: Sequence[str],
) -> pd.Series:
    """Permutation importance of the ``cols`` of one outer fold at that fold's nested τ (3c)."""
    # ``full`` holds the selected columns, controls and the first-buyer flag as auxiliary (C4c)
    xtr = full.iloc[tr]
    tau = inner_tau(xtr, y.iloc[tr], groups.iloc[tr], settings, splitter, None, list(cols))
    fitted = make_pipeline(full, settings, None, list(cols)).fit(xtr, y.iloc[tr])
    scorer = make_scorer(_f1_at_tau, response_method="predict_proba", tau=tau)
    res = permutation_importance(
        fitted,
        full.iloc[va],
        y.iloc[va],
        scoring=scorer,
        n_repeats=settings.n_repeats,
        random_state=settings.seed,
    )
    return pd.Series(res.importances_mean, index=full.columns).reindex(list(cols))


def write_importance_report(table: pd.DataFrame, out: Path) -> None:
    """Write the permutation table to ``out`` as markdown.

    Args:
        table: Frame from ``permutation_report``.
        out: Destination file; parent directories are created.
    """
    lines = ["# Feature importance (interpretation only)", "", "| feature | importance | std |"]
    lines.append("|---|---|---|")
    cells = [table.index.to_series().astype(str), *(table[c].map("{:.4f}".format) for c in table)]
    lines += ("| " + reduce(lambda a, b: a + " | " + b, cells) + " |").tolist()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
