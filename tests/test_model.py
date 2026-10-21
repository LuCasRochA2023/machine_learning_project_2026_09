"""Tests for project.model (contract C9 (docs/DESIGN.md), C11, C12)."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from project.config import Settings
from project.data import clean, load_raw
from project.features import build_matrix, engineer
from project.model import (
    FirstBuyerZero,
    baseline_f1,
    f1,
    fit_fold,
    make_estimator,
    make_pipeline,
    oof_predict,
    pool_folds,
    tune_threshold,
    with_aux,
)
from project.split import TimeBlockSplit

FLAG = "prior_purchase_count"

SAMPLE = Path(__file__).resolve().parents[1] / "data" / "sample"


@pytest.fixture(scope="module")
def prepared() -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    raw = load_raw(SAMPLE)
    settings = Settings()
    eng = engineer(clean(raw.train, settings), raw.clientes, settings)
    x, y = build_matrix(eng, settings)
    return (
        x.reset_index(drop=True),
        y.reset_index(drop=True),
        eng["purchase_date"].reset_index(drop=True),
    )


def test_tune_threshold_in_open_interval_and_separable() -> None:
    y = np.array([0, 0, 0, 1, 1, 1])
    p = np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])
    tau = tune_threshold(p, y)
    assert 0.3 < tau <= 0.7


def test_baseline_and_f1_values() -> None:
    assert baseline_f1(np.array([1, 1, 0])) == pytest.approx(2 * (2 / 3) / (1 + 2 / 3))
    assert f1([1, 1, 0, 0], [1, 0, 0, 0]) == pytest.approx(2 / 3)


def test_log1p_branch_rejects_negative_outside_c4(
    prepared: tuple[pd.DataFrame, pd.Series, pd.Series],
) -> None:
    x, y, _ = prepared
    bad = x.copy()
    bad.loc[0, "Total Bruto"] = -5.0
    with pytest.raises(ValueError, match="negative"):
        make_pipeline(bad, Settings()).fit(bad, y)


def test_oof_selector_sees_fold_train_only_and_threshold_nested(
    prepared: tuple[pd.DataFrame, pd.Series, pd.Series],
) -> None:
    x, y, dates = prepared
    seen: list[int] = []

    def selector(xt: pd.DataFrame, yt: pd.Series, dt: pd.Series) -> list[str]:
        seen.append(len(xt))
        return list(xt.columns[:10]) + ["payment_type"]

    settings = Settings()
    splitter = TimeBlockSplit(settings.n_blocks, settings.embargo_days)
    res = oof_predict(x, y, splitter, dates, dates, settings, selector=selector)
    assert len(seen) == settings.n_blocks - 1 and max(seen) < len(x)
    assert np.isnan(res.proba).sum() > 0 and not np.isnan(res.pred[~np.isnan(res.proba)]).any()
    assert all(len(c) == 11 for c in res.selected)


def test_c4c_flag_is_auxiliary_on_selected_subset(
    prepared: tuple[pd.DataFrame, pd.Series, pd.Series],
) -> None:
    """B1: first buyers are zero-filled although the flag is not a selected feature."""
    x, y, _ = prepared
    settings = Settings()
    cols = [settings.first_buyer_columns[3], "Total Bruto"]  # consensus-like set, no flag
    xs = with_aux(x, cols)
    sub = make_pipeline(xs, settings, None, cols).fit(xs, y)
    full = make_pipeline(x, settings).fit(x, y)
    pre_s, pre_f = sub.named_steps["preprocess"], full.named_steps["preprocess"]
    names_s, names_f = list(pre_s.get_feature_names_out()), list(pre_f.get_feature_names_out())
    assert not any(FLAG in n for n in names_s), "flag or its indicator leaked into the output"
    first = (x[FLAG] == 0).to_numpy()
    assert first.any()
    a = pre_s.transform(xs)[:, names_s.index(f"num__{cols[0]}")]
    b = pre_f.transform(x)[:, names_f.index(f"num__{cols[0]}")]
    assert np.allclose(a[first], b[first]), "first-buyer fill differs without the flag"


def test_first_buyer_zero_raises_without_flag() -> None:
    fill = FirstBuyerZero(("a", "b"), ("a",), "flag")
    with pytest.raises(ValueError, match="flag"):
        fill.fit(np.ones((2, 2))).transform(np.ones((2, 2)))


def test_make_pipeline_rejects_unselected_non_flag_column(
    prepared: tuple[pd.DataFrame, pd.Series, pd.Series],
) -> None:
    x, _, _ = prepared
    with pytest.raises(ValueError, match="unselected"):
        make_pipeline(x, Settings(), None, list(x.columns[:3]))


def test_fit_fold_and_pool_folds_reproduce_oof_predict(
    prepared: tuple[pd.DataFrame, pd.Series, pd.Series],
) -> None:
    """M1: ``oof_predict`` is the pooling of ``fit_fold`` calls, the one fold-fitting path."""
    x, y, dates = prepared
    settings = Settings()
    splitter = TimeBlockSplit(settings.n_blocks, settings.embargo_days)
    want = oof_predict(x, y, splitter, dates, dates, settings)
    rows = list(splitter.split(x, y, groups=dates))
    folds = [fit_fold(x, y, dates, r, splitter, settings, list(x), None) for r in rows]
    got = pool_folds(y, dates, splitter, [va for _, va in rows], folds)
    assert np.array_equal(got.proba, want.proba, equal_nan=True)
    assert got.thresholds == want.thresholds and got.f1 == want.f1
    assert got.train_rows == want.train_rows and got.inner_folds == want.inner_folds
    assert got.block_rows == want.block_rows and got.pred_share == want.pred_share


def test_make_estimator_is_the_homework_family() -> None:
    est = make_estimator(Settings(), C=10.0)
    assert isinstance(est, LogisticRegression) and est.C == 10.0
    assert est.random_state == Settings().seed
