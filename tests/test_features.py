"""Tests for project.features (contract C5 (docs/DESIGN.md)-C7)."""

from pathlib import Path

import pandas as pd

from project.config import Settings
from project.data import clean, load_raw
from project.features import build_matrix, engineer

SAMPLE = Path(__file__).resolve().parents[1] / "data" / "sample"


def _engineered() -> tuple[pd.DataFrame, pd.DataFrame]:
    raw = load_raw(SAMPLE)
    settings = Settings()
    return clean(raw.train, settings), engineer(clean(raw.train, settings), raw.clientes, settings)


def test_engineer_adds_calendar_and_keeps_index() -> None:
    cleaned, eng = _engineered()
    assert eng.index.equals(cleaned.index)
    assert eng["month"].dropna().between(1, 12).all()
    assert eng["weekday"].dropna().between(0, 6).all()


def test_engineer_does_not_mutate_input() -> None:
    raw = load_raw(SAMPLE)
    cleaned = clean(raw.train, Settings())
    before = cleaned.copy(deep=True)
    engineer(cleaned, raw.clientes, Settings())
    pd.testing.assert_frame_equal(cleaned, before)


def test_build_matrix_nominal_has_no_nan_and_controls_flag() -> None:
    _, eng = _engineered()
    x, y = build_matrix(eng, Settings())
    assert y is not None and len(y) == len(x)
    assert not x[["month", "weekday", "payment_type", "island"]].isna().any().any()
    assert "random_noise" not in x.columns
    assert "random_noise" in build_matrix(eng, Settings(), controls=True)[0].columns


def test_build_matrix_without_target_returns_none() -> None:
    raw = load_raw(SAMPLE)
    settings = Settings()
    x, y = build_matrix(engineer(clean(raw.test, settings), raw.clientes, settings), settings)
    assert y is None and len(x) == len(raw.test)
