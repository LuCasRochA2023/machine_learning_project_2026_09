"""Tests for project.algorithms (design note 3c (docs/DESIGN.md), the course brief)."""

import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from project import algorithms
from project.algorithms import (
    ALGORITHMS,
    GRIDS,
    Tuned,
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
    knn = Tuned("knn", {"n_neighbors": 7}, 0.6, 0.7, ({"n_neighbors": 5}, {"n_neighbors": 7}))
    write_outputs(table, knn, knn, tmp_path)
    assert "per outer fold: [{'n_neighbors': 5}, {'n_neighbors': 7}]" in (
        tmp_path / "models.md"
    ).read_text("utf-8")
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
    assert len(res.pred_share) == len(res.train_rows) == len(res.inner_folds) == len(res.thresholds)
    assert len(res.block_rows) == settings.n_blocks
    assert res.fold_params == ({"C": 1.0},) * len(res.thresholds)
    best, auc = tune("logistic_regression", prep, settings, base.features)
    assert best == {"C": 1.0} and 0.0 <= auc <= 1.0


def test_persisted_homework_model_is_tuned_logistic_regression(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """docs/DESIGN.md L439: models.json holds the tuned LR (with a C), whatever row is strongest."""
    cols = {"baseline_f1": [0.72, 0.72], "mean_tau": [0.3, 0.3], "seconds": [1.0, 1.0]}
    table = pd.DataFrame(
        {"oof_f1": [0.70, 0.74], **cols},
        index=pd.Index(["logistic_regression", "gaussian_nb"], name="algorithm"),
    )
    tuned = {
        "logistic_regression": ({"C": 0.1}, 0.6),
        "gaussian_nb": ({"var_smoothing": 1e-7}, 0.7),
    }
    base = SimpleNamespace(primary=SimpleNamespace(selected=()), features=["a"])
    monkeypatch.setattr(algorithms, "prepare", lambda *a, **k: None)
    monkeypatch.setattr(algorithms, "run_oof", lambda *a, **k: base)
    monkeypatch.setattr(algorithms, "compare", lambda *a, **k: table)
    monkeypatch.setattr(algorithms, "tune", lambda name, *a, **k: tuned[name])
    monkeypatch.setattr(
        algorithms,
        "nested_tuned_oof",
        lambda *a, **k: SimpleNamespace(f1=0.73, fold_params=({"C": 0.1},)),
    )
    algorithms.run(tmp_path, tmp_path, Settings())
    spec = json.loads((tmp_path / "models.json").read_text("utf-8"))
    assert spec["name"] == "logistic_regression" and "C" in spec["params"]
    assert "gaussian_nb" in (tmp_path / "models.md").read_text("utf-8")
    assert load_factory(tmp_path / "models.json", Settings())().C == 0.1
