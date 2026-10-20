"""Preprocessing pipeline, metric and nested out-of-fold evaluation (contract C9, C11, C12)."""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from functools import partial

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from project.config import Settings
from project.split import TimeBlockSplit, date_blocks, inner_splitter

LOG = logging.getLogger(__name__)
LR_MAX_ITER = 2000
FLOAT_NOISE = 1e-9  # relative gap below which spend_180d > prior_total_spend is float noise
CONTROL_COLUMNS = ("random_noise", "shadow")  # unskewed controls: identity branch (design note 3b)
FIRST_BUYER_FLAG = "prior_purchase_count"  # auxiliary input of the first-buyer fill (C4c)
INDICATOR = "missingindicator_"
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
    train_rows: tuple[int, ...] = ()
    inner_folds: tuple[int, ...] = ()
    block_rows: tuple[int, ...] = ()
    fold_params: tuple[dict[str, object], ...] = ()


def f1(y_true: Iterable[int], y_pred: Iterable[int]) -> float:
    """F1 on class 1 with hard labels (C11).

    Args:
        y_true: True binary labels.
        y_pred: Predicted binary labels.

    Returns:
        The F1 score of class 1; 0.0 when undefined.
    """
    return float(f1_score(y_true, y_pred, pos_label=1, average="binary", zero_division=0))


def baseline_f1(y: Iterable[int]) -> float:
    """Constant-positive baseline $F_1 = 2p / (1 + p)$ with $p$ the positive rate (C11).

    Args:
        y: Binary labels.

    Returns:
        The F1 of predicting class 1 for every row.
    """
    p = float(np.mean(np.asarray(list(y))))
    return 2 * p / (1 + p)


def _log1p_checked(z: np.ndarray) -> np.ndarray:
    """log1p that refuses negatives: cleaning must have made every value >= 0 or NaN (design note 3b)."""
    if np.nanmin(z, initial=0.0) < 0:
        raise ValueError("log1p branch received a negative value outside the C4 columns")
    return np.log1p(z)


def _imputer(indicator: bool = True) -> SimpleImputer:
    return SimpleImputer(strategy="median", add_indicator=indicator, keep_empty_features=True)


class FirstBuyerZero(TransformerMixin, BaseEstimator):
    """Zero-fill ``targets`` on rows whose ``flag`` column equals 0 (R3 rule 3, C4c).

    Positions are resolved against ``columns``, the input order of the preceding median imputer
    (its output starts with those columns). Targets absent from ``columns`` are skipped; the flag
    must be present whenever a target is (auxiliary input, never dropped before this step), else
    ``transform`` raises. Stateless; O(n).
    """

    def __init__(
        self, columns: tuple[str, ...] = (), targets: tuple[str, ...] = (), flag: str = ""
    ) -> None:
        """Store the input column order, the columns to zero and the first-buyer flag column."""
        self.columns = columns
        self.targets = targets
        self.flag = flag

    def fit(self, X: np.ndarray, y: object = None) -> FirstBuyerZero:  # noqa: N803
        """Record the input width; nothing is learned."""
        self.n_features_in_ = np.asarray(X).shape[1]
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:  # noqa: N803
        """Return a copy of ``X`` with the target columns set to 0 on first-buyer rows.

        Raises:
            ValueError: if a target column is present but the flag column is not.
        """
        out = np.array(X, dtype=float, copy=True)
        pos = [self.columns.index(c) for c in self.targets if c in self.columns]
        if not pos:
            return out
        if self.flag not in self.columns:
            raise ValueError(f"FirstBuyerZero: flag {self.flag!r} missing from the input (C4c)")
        first = out[:, self.columns.index(self.flag)] == 0
        out[np.ix_(first, pos)] = 0.0
        return out

    def get_feature_names_out(self, input_features: object = None) -> np.ndarray:
        """One-to-one: the input names pass through."""
        return np.asarray(input_features, dtype=object)


def _clamp_window(z: np.ndarray, lo: int, mid: int, hi: int) -> np.ndarray:
    """Clip column ``mid`` into ``[z[:, lo], z[:, hi]]`` row-wise (R3 rule 2c); a copy.

    Where ``z[:, lo]`` exceeds ``z[:, hi]`` by float noise only (<= ``FLOAT_NOISE`` relative),
    ``z[:, hi]`` is raised to ``z[:, lo]`` first (DESIGN.md step-3 C4b); larger gaps stay as they
    are. Stateless, O(n).
    """
    out = np.array(z, dtype=float, copy=True)
    out[:, hi] = np.where(_noise_gap(out[:, lo], out[:, hi]), out[:, lo], out[:, hi])
    out[:, mid] = np.maximum(np.minimum(out[:, mid], out[:, hi]), out[:, lo])
    return out


def _noise_gap(lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """True where ``lo > hi`` by no more than float noise relative to ``max(1, |hi|)``."""
    return (lo > hi) & ((lo - hi) <= FLOAT_NOISE * np.maximum(1.0, np.abs(hi)))


def _clamp_step(columns: tuple[str, ...]) -> FunctionTransformer:
    """Stateless row-wise ``spend_365d`` clamp; identity when a window column is absent."""
    names = ("spend_180d", "spend_365d", "prior_total_spend")
    if not all(c in columns for c in names):
        return FunctionTransformer(feature_names_out="one-to-one")
    lo, mid, hi = (columns.index(c) for c in names)
    func = partial(_clamp_window, lo=lo, mid=mid, hi=hi)
    return FunctionTransformer(func, feature_names_out="one-to-one")


def _impute_step(numeric: list[str], settings: Settings, indicator: bool = True) -> Pipeline:
    """Composite impute: median + indicator -> first-buyer zero-fill -> window clamp."""
    cols = tuple(numeric)
    fill = FirstBuyerZero(cols, settings.first_buyer_columns, FIRST_BUYER_FLAG)
    return Pipeline(
        [("median", _imputer(indicator)), ("first_buyer", fill), ("clamp", _clamp_step(cols))]
    )


def _numeric_branches(
    numeric: list[str], settings: Settings, indicator: bool = True
) -> tuple[Pipeline, Pipeline]:
    """Numeric branch (impute, checked log1p, scale) and its identity twin without the log1p."""
    log1p = FunctionTransformer(_log1p_checked, feature_names_out="one-to-one")
    num = Pipeline(
        [
            ("impute", _impute_step(numeric, settings, indicator)),
            ("log1p", log1p),
            ("scale", StandardScaler()),
        ]
    )
    num_id = Pipeline([("impute", _imputer(indicator)), ("scale", StandardScaler())])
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


class AuxColumnTransformer(ColumnTransformer):
    """``ColumnTransformer`` that drops auxiliary columns (and their indicators) from its output.

    The first-buyer flag is fitted and used for the fill through the numeric branch even when it
    is not a selected feature (C4c); ``drop_aux`` removes its ``num__<flag>`` and missing-indicator
    columns afterwards so the estimator never sees it.
    """

    def __init__(
        self,
        transformers: list[tuple[str, object, list[str]]],
        *,
        sparse_threshold: float = 0.0,
        drop_aux: tuple[str, ...] = (),
    ) -> None:
        """Store the blocks and the auxiliary source columns to drop from the output."""
        super().__init__(transformers, sparse_threshold=sparse_threshold)
        self.drop_aux = drop_aux

    def _keep(self) -> np.ndarray:
        names = ColumnTransformer.get_feature_names_out(self)
        aux = [f"num__{p}{c}" for c in self.drop_aux for p in ("", INDICATOR)]
        return ~np.isin(names, aux)

    def fit_transform(self, X: pd.DataFrame, y: object = None, **params: object) -> np.ndarray:  # noqa: N803
        """Fit, transform and drop the auxiliary columns."""
        out = super().fit_transform(X, y, **params)
        return out[:, self._keep()]

    def transform(self, X: pd.DataFrame, **params: object) -> np.ndarray:  # noqa: N803
        """Transform and drop the auxiliary columns."""
        return super().transform(X, **params)[:, self._keep()]

    def get_feature_names_out(self, input_features: object = None) -> np.ndarray:
        """Output names without the auxiliary columns."""
        return ColumnTransformer.get_feature_names_out(self, input_features)[self._keep()]


def make_estimator(settings: Settings, **params: object) -> LogisticRegression:
    """The homework model family (design note 3c): L2 logistic regression, one definition.

    Args:
        settings: Provides the seed.
        **params: Overrides, e.g. the ``C`` chosen by the nested grid search.

    Returns:
        An unfitted ``LogisticRegression``.
    """
    base: dict[str, object] = {"max_iter": LR_MAX_ITER, "random_state": settings.seed}
    return LogisticRegression(**{**base, **params})


def with_aux(X: pd.DataFrame, selected: Iterable[str]) -> pd.DataFrame:  # noqa: N803
    """``selected`` columns of ``X`` plus the first-buyer flag when it is not selected (C4c).

    Args:
        X: Model matrix.
        selected: Selected column names.

    Returns:
        ``X`` restricted to the selected columns plus the flag when present.
    """
    cols = list(selected)
    if FIRST_BUYER_FLAG in X.columns and FIRST_BUYER_FLAG not in cols:
        cols.append(FIRST_BUYER_FLAG)
    return X[cols]


def _partition_columns(
    X: pd.DataFrame,  # noqa: N803
    settings: Settings,
    selected: Sequence[str] | None,
) -> tuple[tuple[str, ...], list[str], list[str], list[str]]:
    """Split ``X`` into (auxiliary, nominal, identity, log-scaled numeric) column lists.

    Raises:
        ValueError: if ``X`` holds a column outside ``selected`` other than the first-buyer flag.
    """
    chosen = list(X.columns) if selected is None else list(selected)
    aux = tuple(c for c in X.columns if c not in chosen)
    if aux not in ((), (FIRST_BUYER_FLAG,)):
        raise ValueError(f"make_pipeline: unselected columns {aux} (only the first-buyer flag)")
    nominal = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]
    skip_log = (*settings.identity_columns, *CONTROL_COLUMNS)  # 3b: no log1p on unskewed/control
    ident = [c for c in skip_log if c in X.columns]
    numeric = [c for c in X.columns if c not in nominal and c not in ident]
    return aux, nominal, ident, numeric


def make_pipeline(
    X: pd.DataFrame,  # noqa: N803
    settings: Settings,
    estimator: BaseEstimator | None = None,
    selected: Sequence[str] | None = None,
) -> Pipeline:
    """Build the C9 pipeline: ``preprocess`` (fit on fold-train only) then the estimator.

    Numeric branch: median impute (+ indicator) -> checked ``log1p`` -> scale; the
    ``identity_columns`` skip the ``log1p``; nominal columns take a constant ``"missing"``
    imputer and a one-hot encoder that groups rare and unseen levels (no NaN, fixed width).
    A ``KNeighborsClassifier`` gets the two numeric branches only, without missing indicators
    and without the one-hot block, so no dummy enters a Euclidean distance (R4, C15).

    Args:
        X: Model matrix; only its column names and dtypes are read.
        settings: Provides ``identity_columns``, ``min_frequency`` and the seed.
        estimator: Final estimator; default ``make_estimator(settings)`` (design note 3c).
        selected: Model features; default all of ``X``. ``X`` may hold the first-buyer flag on
            top of them (``with_aux``): it fills the first buyers, then leaves the output (C4c).

    Returns:
        An unfitted ``Pipeline``.

    Raises:
        ValueError: if ``X`` holds a column outside ``selected`` other than the flag.
    """
    aux, nominal, ident, numeric = _partition_columns(X, settings, selected)
    est = estimator
    if est is None:  # not `or`: ensembles define __len__ and are falsy before fitting
        est = make_estimator(settings)
    distance = isinstance(est, KNeighborsClassifier)  # R4: Euclidean distance on numerics only
    num, num_id = _numeric_branches(numeric, settings, indicator=not distance)
    blocks = [("num", num, numeric), ("num_id", num_id, ident)]
    if not distance:
        blocks.append(("cat", _nominal_branch(settings), nominal))
    preprocess = AuxColumnTransformer(blocks, sparse_threshold=0.0, drop_aux=aux)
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
    selected: Sequence[str] | None = None,
) -> float:
    """Nested threshold: fit on inner-train, predict inner-validation, tune τ (fold-train only).

    Args:
        X: Fold-train feature matrix (selected columns plus the flag, see ``with_aux``).
        y: Fold-train target.
        groups: Fold-train customer ids for group-aware inner splitting.
        settings: Thresholds and seed.
        outer: The outer splitter, from which the inner splitter is derived.
        factory: Optional estimator factory; the default estimator when ``None``.
        selected: Model features inside ``X``; all of ``X`` when ``None``.

    Returns:
        The cut-off threshold τ maximising F1 on the pooled inner-validation predictions.
    """
    probas, labels = [], []
    for itr, iva in inner_splitter(outer, settings).split(X, y, groups=groups):
        pipe = make_pipeline(X, settings, factory() if factory else None, selected)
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
    selected: Sequence[str] | None = None,
) -> tuple[np.ndarray, float]:
    """Nested τ on fold-train, refit on all fold-train rows; return validation proba and τ.

    ``xtr`` and ``xva`` hold the selected columns plus the flag (``with_aux``).
    """
    tau = inner_tau(xtr, ytr, gtr, settings, outer, factory, selected)
    fitted = make_pipeline(xtr, settings, factory() if factory else None, selected)
    fitted.fit(xtr, ytr)
    return fitted.predict_proba(xva)[:, 1], tau


@dataclass(frozen=True)
class Fold:
    """Per-outer-fold output of ``_outer_fold``."""

    cols: tuple[str, ...]
    proba: np.ndarray
    tau: float
    n_train: int
    n_inner: int
    n_valid: int


def fit_fold(
    X: pd.DataFrame,  # noqa: N803
    y: pd.Series,
    groups: pd.Series,
    rows: tuple[np.ndarray, np.ndarray],
    splitter: object,
    settings: Settings,
    cols: Sequence[str],
    factory: EstimatorFactory | None,
) -> Fold:
    """One outer fold once ``cols`` is chosen: nested τ, refit on the selection plus the flag (C4c).

    The single place a fold is fitted; ``oof_predict`` and ``nested_tuned_oof`` both call it.

    Args:
        X: Model matrix, positional with ``y`` and ``groups``.
        y: Binary target.
        groups: Splitter groups.
        rows: ``(train, validation)`` positional row indices of the outer fold.
        splitter: Outer splitter; the inner one is derived from it.
        settings: Seed and tables.
        cols: Selected columns.
        factory: Zero-argument estimator factory; None = logistic regression.

    Returns:
        The fitted ``Fold`` with validation probabilities, τ and sizes.
    """
    tr, va = rows
    xtr, xva = with_aux(X.iloc[tr], cols), with_aux(X.iloc[va], cols)
    gtr = groups.iloc[tr]
    p, tau = fold_fit_predict(xtr, y.iloc[tr], gtr, xva, settings, splitter, factory, cols)
    n_inner = inner_splitter(splitter, settings).get_n_splits(xtr, y.iloc[tr], groups=gtr)
    return Fold(tuple(cols), p, tau, len(tr), n_inner, len(va))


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
) -> Fold:
    """One outer fold: select on train, then ``fit_fold``."""
    tr = rows[0]
    cols = list(selector(X.iloc[tr], y.iloc[tr], dates.iloc[tr])) if selector else list(X)
    return fit_fold(X, y, groups, rows, splitter, settings, cols, factory)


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
    vas: list[np.ndarray] = []
    folds: list[Fold] = []
    for tr, va in splitter.split(X, y, groups=groups):
        row = (tr, va)
        folds.append(_outer_fold(X, y, groups, dates, row, splitter, settings, selector, factory))
        vas.append(va)
    return pool_folds(y, dates, splitter, vas, folds)


def pool_folds(
    y: pd.Series, dates: pd.Series, splitter: object, vas: list[np.ndarray], folds: list[Fold]
) -> OOFResult:
    """Scatter per-fold probabilities and labels (at each fold's τ) into row-aligned arrays.

    Args:
        y: Binary target.
        dates: Row dates.
        splitter: Outer splitter, used for the block row counts.
        vas: Validation row indices per fold.
        folds: Fitted folds, same order as ``vas``.

    Returns:
        An ``OOFResult`` pooled over validated rows.
    """
    proba = np.full(len(y), np.nan)
    pred = proba.copy()
    for va, fold in zip(vas, folds, strict=True):
        proba[va], pred[va] = fold.proba, (fold.proba >= fold.tau).astype(int)
    blocks = _block_rows(splitter, dates, [f.n_valid for f in folds])
    return _pooled(y, proba, pred, folds, blocks)


def _pooled(
    y: pd.Series, proba: np.ndarray, pred: np.ndarray, folds: list[Fold], blocks: tuple[int, ...]
) -> OOFResult:
    """Assemble the ``OOFResult``: F1 pooled over validated rows, per-fold τ, sets and sizes."""
    seen = ~np.isnan(proba)
    score = f1(y.to_numpy()[seen], pred[seen].astype(int))
    return OOFResult(
        proba,
        pred,
        tuple(f.tau for f in folds),
        score,
        tuple(f.cols for f in folds),
        tuple(float((f.proba >= f.tau).mean()) for f in folds),
        tuple(f.n_train for f in folds),
        tuple(f.n_inner for f in folds),
        blocks,
    )


def _block_rows(splitter: object, dates: pd.Series, valid_rows: list[int]) -> tuple[int, ...]:
    """Rows per date block for a time splitter (C8b); validated-fold sizes otherwise."""
    if isinstance(splitter, TimeBlockSplit):
        return tuple(len(b) for b in date_blocks(dates, splitter.n_blocks))
    return tuple(valid_rows)
