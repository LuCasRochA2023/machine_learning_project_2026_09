"""Tests for project.select (contract C10 (docs/DESIGN.md))."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from project.config import Settings
from project.data import clean, load_raw
from project.features import build_matrix, engineer
from project.select import (
    CONTROLS,
    _source_columns,
    _spearman_filter,
    add_shadow,
    consensus,
    permutation_report,
    select_features,
    write_importance_report,
)
from project.split import TimeBlockSplit

SAMPLE = Path(__file__).resolve().parents[1] / "data" / "sample"


@pytest.fixture(scope="module")
def prepared() -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    raw = load_raw(SAMPLE)
    settings = Settings()
    eng = engineer(clean(raw.train, settings), raw.clientes, settings)
    x, y = build_matrix(eng, settings, controls=True)
    dates = eng["purchase_date"].reset_index(drop=True)
    return x.reset_index(drop=True), y.reset_index(drop=True), dates


def test_consensus_majority() -> None:
    sets = [["a", "b"], ["a", "c"], ["a", "b"]]
    assert consensus(sets) == ["a", "b"]


def test_shadow_is_seeded_permutation_of_noise() -> None:
    x = pd.DataFrame({"random_noise": np.arange(50.0), "f": np.ones(50)})
    a, b = add_shadow(x, Settings()), add_shadow(x, Settings())
    assert a["shadow"].equals(b["shadow"])
    assert sorted(a["shadow"]) == sorted(x["random_noise"])
    assert not a["shadow"].equals(x["random_noise"])


def test_source_columns_maps_indicator_and_onehot_names() -> None:
    cols = ["Total Imp_", "payment_type", "commercial_zone", "commercial_region"]
    names = [
        "num__Total Imp_",
        "num__missingindicator_Total Imp_",
        "cat__payment_type_Maybe 1",
        "cat__commercial_region_infrequent_sklearn",
    ]
    assert _source_columns(names, cols) == [
        "Total Imp_",
        "Total Imp_",
        "payment_type",
        "commercial_region",
    ]


def test_spearman_filter_drops_collinear_lower_mi() -> None:
    rng = np.random.default_rng(1)
    a = rng.normal(size=200)
    x = pd.DataFrame({"a": a, "b": a * 2 + 1, "c": rng.normal(size=200)})
    mi = pd.Series({"a": 0.5, "b": 0.4, "c": 0.1})
    assert _spearman_filter(x, mi, 0.95) == ["a", "c"]


def test_select_features_never_returns_controls_and_keeps_min(
    prepared: tuple[pd.DataFrame, pd.Series, pd.Series],
) -> None:
    x, y, dates = prepared
    settings = Settings()
    splitter = TimeBlockSplit(settings.n_blocks, settings.embargo_days)
    tr, _ = next(iter(splitter.split(x, y, groups=dates)))
    kept = select_features(x.iloc[tr], y.iloc[tr], dates.iloc[tr], settings)
    assert not set(kept) & set(CONTROLS)
    assert len(kept) >= 1 and set(kept) <= set(x.columns)


def test_permutation_report_has_controls_and_writes(
    prepared: tuple[pd.DataFrame, pd.Series, pd.Series], tmp_path: Path
) -> None:
    x, y, dates = prepared
    settings = Settings(n_repeats=2)
    splitter = TimeBlockSplit(settings.n_blocks, settings.embargo_days)
    table = permutation_report(x, y, splitter, dates, ["Total Bruto", "payment_type"], settings)
    assert set(CONTROLS) <= set(table.index)
    out = tmp_path / "fi.md"
    write_importance_report(table, out)
    assert "random_noise" in out.read_text(encoding="utf-8")


def test_noise_floor_keeps_only_features_above_both_controls() -> None:
    from project.select import _above_noise_floor

    imp = pd.Series({"a": 0.9, "b": 0.2, "c": 0.1, "random_noise": 0.2, "shadow": 0.05})
    assert _above_noise_floor(imp) == {"a"}
    assert _above_noise_floor(imp.drop(["random_noise", "shadow"])) == {"a", "b", "c"}
