"""Tests for project.config (contract C14 (docs/DESIGN.md))."""

from pathlib import Path

import pytest

from project.config import Settings


def test_defaults_match_design_tables(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    s = Settings()
    assert (s.embargo_days, s.n_blocks, s.sentinel_cap) == (90, 6, 1e6)
    assert set(s.sentinel_columns) <= set(s.nonneg_columns)
    assert s.baseline_f1 == pytest.approx(0.7173)


def test_env_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("REPEAT_SEED", "7")
    assert Settings().seed == 7
