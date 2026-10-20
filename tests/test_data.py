"""Tests for project.data (contract C1 (docs/DESIGN.md)-C4)."""

from pathlib import Path

import pandas as pd
import pandera.errors
import pytest

from project.config import Settings
from project.data import RawData, _consistency_rules, clean, load_raw

SAMPLE = Path(__file__).resolve().parents[1] / "data" / "sample"


def test_consistency_rules_returns_new_frame_and_keeps_caller_untouched() -> None:
    """m6: the R3 rules mask on a copy; the frame passed in is not mutated."""
    frame = pd.DataFrame(
        {
            "prior_total_spend": [100.0, 100.0],
            "prior_purchase_count": [2, 2],
            "prior_max_purchase_value": [50.0, 500.0],
        }
    )
    before = frame.copy()
    out = _consistency_rules(frame, 1.0)
    pd.testing.assert_frame_equal(frame, before)
    assert out is not frame and out["prior_max_purchase_value"].isna().tolist() == [False, True]


def test_load_raw_returns_four_frames() -> None:
    raw = load_raw(SAMPLE)
    assert isinstance(raw, RawData)
    assert raw.train.shape[1] == 39 and raw.test.shape[1] == 38
    assert len(raw.test) == len(raw.sample_submission) == 986


def test_load_raw_rejects_duplicate_id(tmp_path: Path) -> None:
    for name in ("train", "test", "clientes", "sample_submission"):
        (tmp_path / f"{name}.csv").write_bytes((SAMPLE / f"{name}.csv").read_bytes())
    sub = pd.read_csv(tmp_path / "sample_submission.csv")
    sub.loc[1, "ID"] = sub.loc[0, "ID"]
    sub.to_csv(tmp_path / "sample_submission.csv", index=False)
    with pytest.raises(pandera.errors.SchemaErrors):
        load_raw(tmp_path)


def _toy() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "ID": [1, 2, 3],
            "customer_id": [10, 10, 11],
            "purchase_date": ["2020-01-02", "2020-02-03", None],
            "prior_mean_purchase_value": [5.0, 1e9, None],
            "spend_365d": [-3.0, 7.0, None],
            "days_since_previous_purchase": [-4.0, 2.0, None],
            "prior_mean_gap_days": [1.0, 2.0, None],
            "repeat_purchase_90d": [1, 0, 1],
        }
    )


def test_clean_sentinel_negative_and_all_null() -> None:
    frame = _toy()
    before = frame.copy(deep=True)
    out = clean(frame, Settings())
    pd.testing.assert_frame_equal(frame, before)
    assert out["ID"].tolist() == [1, 2]
    assert pd.isna(out.loc[1, "prior_mean_purchase_value"])
    assert pd.isna(out.loc[0, "spend_365d"]) and pd.isna(out.loc[0, "days_since_previous_purchase"])
    assert out["purchase_date"].dtype.kind == "M"


def test_clean_handles_frame_without_target() -> None:
    out = clean(_toy().drop(columns="repeat_purchase_90d"), Settings())
    assert len(out) == 2


def test_load_raw_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_raw(tmp_path)
