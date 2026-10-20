"""Tests for project.algorithms (design note 3c (docs/DESIGN.md), the course brief)."""

from pathlib import Path

import pandas as pd
import pytest

from project.algorithms import (
    ALGORITHMS,
    GRIDS,
    factory_for,
    load_factory,
    nested_tuned_oof,
    replay_selector,
    tune,
    write_outputs,
)
from project.config import Settings
from project.pipeline import prepare, run_oof

SAMPLE = Path(__file__).resolve().parents[1] / "data" / "sample"


def test_algorithm_list_is_vanilla_sklearn() -> None:
    assert len(ALGORITHMS) >= 5 and set(GRIDS) == set(ALGORITHMS)
    for name, build in ALGORITHMS.items():
        est = build(Settings())
        assert type(est).__module__.startswith("sklearn."), name
        assert set(GRIDS[name]) <= set(est.get_params()), name


def test_replay_selector_and_factory_roundtrip(tmp_path: Path) -> None:
    select = replay_selector((("a", "b"), ("c",)))
    dummy = pd.DataFrame({"a": [1]})
    assert select(dummy, dummy["a"], dummy["a"]) == ["a", "b"]
    assert select(dummy, dummy["a"], dummy["a"]) == ["c"]
    table = pd.DataFrame(
        {"oof_f1": [0.7], "baseline_f1": [0.72], "mean_tau": [0.3], "seconds": [1.0]},
        index=pd.Index(["knn"], name="algorithm"),
    )
    write_outputs(table, {"n_neighbors": 7}, "knn", 0.6, 0.7, tmp_path)
    est = load_factory(tmp_path / "models.json", Settings())()
    assert est.n_neighbors == 7
    assert factory_for("knn", Settings())().n_neighbors == 5
    assert "| knn | 0.7000 | 0.7200 | 0.30 | 1.0 |" in (tmp_path / "models.md").read_text("utf-8")


def test_nested_tuned_oof_smoke_on_sample(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(GRIDS, "logistic_regression", {"C": [1.0]})
    settings = Settings()
    prep = prepare(SAMPLE, settings)
    base = run_oof(prep, settings, with_secondary=False)
    res = nested_tuned_oof("logistic_regression", prep, settings, base.primary.selected)
    assert 0.0 <= res.f1 <= 1.0 and len(res.thresholds) == settings.n_blocks - 1
    best, auc = tune("logistic_regression", prep, settings, base.features)
    assert best == {"C": 1.0} and 0.0 <= auc <= 1.0
