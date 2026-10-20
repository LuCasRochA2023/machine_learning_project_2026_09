"""Tests for project.split (contract C8 (docs/DESIGN.md))."""

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import GroupKFold

from project.config import Settings
from project.split import (
    TimeBlockSplit,
    inner_splitter,
    make_group_splitter,
    primary_splitter,
)


def _dates(n: int = 600) -> pd.Series:
    rng = np.random.default_rng(0)
    days = rng.integers(0, 1500, n)
    return pd.Series(pd.Timestamp("2018-01-01") + pd.to_timedelta(days, unit="D"))


def test_embargo_expanding_window_and_shuffled_input() -> None:
    dates = _dates()
    folds = list(TimeBlockSplit(6, 90).split(np.zeros(len(dates)), groups=dates))
    assert len(folds) == 5
    gap = pd.Timedelta(days=90)
    for k, (tr, va) in enumerate(folds):
        assert dates.iloc[tr].max() + gap < dates.iloc[va].min()
        assert not set(tr) & set(va)
        if k:
            assert set(folds[k - 1][0]) <= set(tr)  # expanding window


def test_split_is_deterministic_and_positional() -> None:
    dates = _dates()
    a = list(TimeBlockSplit().split(None, groups=dates))
    b = list(TimeBlockSplit().split(None, groups=dates.to_numpy()))
    assert len(a) == len(b)
    for (tr_a, va_a), (tr_b, va_b) in zip(a, b, strict=True):
        assert np.array_equal(tr_a, tr_b) and np.array_equal(va_a, va_b)


def test_split_requires_dates_without_nat() -> None:
    with pytest.raises(ValueError, match="dates"):
        list(TimeBlockSplit().split(None))
    dates = _dates(60)
    dates.iloc[3] = pd.NaT
    with pytest.raises(ValueError, match="NaT"):
        list(TimeBlockSplit().split(None, groups=dates))


def test_embargo_that_empties_training_raises() -> None:
    dates = pd.Series(pd.date_range("2020-01-01", periods=60, freq="D"))
    with pytest.raises(ValueError, match="without training rows"):
        list(TimeBlockSplit(3, 400).split(None, groups=dates))


def test_group_splitter_disjoint_and_seeded() -> None:
    groups = pd.Series(np.repeat(np.arange(40), 5))
    x = np.zeros(len(groups))
    gk = make_group_splitter(Settings())
    first = [va.tolist() for _, va in gk.split(x, groups=groups)]
    again = [va.tolist() for _, va in make_group_splitter(Settings()).split(x, groups=groups)]
    assert first == again
    for tr, va in gk.split(x, groups=groups):
        assert not set(groups.iloc[tr]) & set(groups.iloc[va])


def test_primary_and_inner_follow_swap_flag() -> None:
    assert isinstance(primary_splitter(Settings()), TimeBlockSplit)
    swapped = Settings(primary_splitter="group")
    assert isinstance(primary_splitter(swapped), GroupKFold)
    assert isinstance(inner_splitter(primary_splitter(Settings()), Settings()), TimeBlockSplit)
    assert isinstance(inner_splitter(primary_splitter(swapped), swapped), GroupKFold)
    assert inner_splitter(primary_splitter(swapped), swapped).get_n_splits() == 3


def test_skip_short_drops_fold_instead_of_raising() -> None:
    days = list(range(0, 50)) + list(range(400, 800, 8))
    dates = pd.Series(pd.Timestamp("2020-01-01") + pd.to_timedelta(days, unit="D"))
    skipping = TimeBlockSplit(4, 90, min_train=5, skip_short=True)
    folds = list(skipping.split(None, groups=dates))
    assert 0 < len(folds) < 3
    with pytest.raises(ValueError, match="without training rows"):
        list(TimeBlockSplit(4, 90).split(None, groups=dates))


def test_get_n_splits_matches_split_when_folds_are_skipped() -> None:
    dates = pd.Series(pd.date_range("2020-01-01", periods=240, freq="D"))
    s = TimeBlockSplit(4, 90, 30, skip_short=True)
    n = len(list(s.split(None, groups=dates)))
    assert n < 3 and s.get_n_splits(None, None, dates) == n
    assert s.get_n_splits() == 3
