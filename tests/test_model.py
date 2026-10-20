"""Tests for project.model (contract C9 (docs/DESIGN.md), C11, C12)."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from project.config import Settings
from project.data import clean, load_raw
from project.features import build_matrix, engineer
from project.model import baseline_f1, f1, make_pipeline, oof_predict, tune_threshold
from project.split import TimeBlockSplit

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
