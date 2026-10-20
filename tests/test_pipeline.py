"""Tests for project.pipeline (end-to-end on the committed sample)."""

from pathlib import Path

import pytest

from project.config import Settings
from project.pipeline import run

SAMPLE = Path(__file__).resolve().parents[1] / "data" / "sample"


@pytest.fixture(scope="module")
def outcome(tmp_path_factory: pytest.TempPathFactory) -> tuple[object, Path]:
    out = tmp_path_factory.mktemp("reports")
    return run(SAMPLE, out, Settings(n_repeats=2)), out


def test_pipeline_runs_on_sample(outcome: tuple[object, Path]) -> None:
    res, out = outcome
    assert (out / "oof.md").is_file() and (out / "feature_importance.md").is_file()
    assert len(res.primary.thresholds) == Settings().n_blocks - 1
    assert 0.0 <= res.primary.f1 <= 1.0 and 0.0 <= res.secondary.f1 <= 1.0


def test_report_carries_measured_lines(outcome: tuple[object, Path]) -> None:
    _, out = outcome
    text = (out / "oof.md").read_text(encoding="utf-8")
    for name in ("oof_f1_primary", "tau_per_fold", "retained_features", "oof_f1_secondary"):
        assert f"measured: {name}" in text


def test_controls_not_in_consensus(outcome: tuple[object, Path]) -> None:
    res, _ = outcome
    assert not {"random_noise", "shadow"} & set(res.features)
