"""Tests for project.split (contract C8 (docs/DESIGN.md))."""

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import GroupKFold

from project.config import Settings
from project.split import (
    TimeBlockSplit,
    date_blocks,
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


def test_date_blocks_disjoint() -> None:
    dates = _dates()
    blocks = date_blocks(dates, 6)
    assert np.array_equal(np.sort(np.concatenate(blocks)), np.arange(len(dates)))
    sets = [set(dates.iloc[b]) for b in blocks]
    assert all(not sets[i] & sets[j] for i in range(6) for j in range(i + 1, 6))
    assert max(dates.iloc[blocks[0]]) < min(dates.iloc[blocks[1]])


def test_outer_gate_skips_short_fold() -> None:
    first = pd.date_range("2020-01-01", periods=100, freq="D")
    rest = pd.date_range("2020-04-10", periods=500, freq="D").repeat(3)
    dates = pd.Series(first.append(rest))
    settings = Settings(embargo_days=0)
    splitter = primary_splitter(settings)
    folds = list(splitter.split(None, groups=dates))
    assert len(folds) == settings.n_blocks - 2
    assert all(len(tr) >= settings.outer_min_train for tr, _ in folds)
    assert splitter.get_n_splits(None, None, dates) == len(folds)


def test_outer_gate_counts_inner_folds_without_raising() -> None:
    """An inner splitter that yields no fold counts as 0 and the outer fold is kept (C8)."""
    days = np.arange(400)
    dates = pd.Series(pd.Timestamp("2020-01-01") + pd.to_timedelta(days, unit="D"))
    inner = TimeBlockSplit(3, 0, 1000, skip_short=True)
    outer = TimeBlockSplit(4, 0, 1, skip_short=True, inner=inner, min_inner_folds=0)
    assert inner.get_n_splits(groups=dates) == 0
    assert len(list(outer.split(None, groups=dates))) == 3
    assert outer.get_n_splits(None, None, dates) == 3
    with pytest.raises(ValueError, match="no fold"):
        list(inner.split(None, groups=dates))
