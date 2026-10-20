"""Tests for the helpers of project.predict (the file contract is in test_contracts.py)."""

from pathlib import Path

import pytest

from project.predict import next_submission_name, submission_prefix


def test_next_submission_name_counts_from_one_and_increments(tmp_path: Path) -> None:
    assert next_submission_name(tmp_path, "ML_Group_31_Version") == "ML_Group_31_Version01.csv"
    (tmp_path / "ML_Group_31_Version01.csv").write_text("x", encoding="utf-8")
    (tmp_path / "other.csv").write_text("x", encoding="utf-8")
    assert next_submission_name(tmp_path, "ML_Group_31_Version") == "ML_Group_31_Version02.csv"


def test_submission_prefix_reads_idea(tmp_path: Path) -> None:
    idea = tmp_path / "handin.yml"
    idea.write_text("kind: ds\nsubmission_prefix: ML_Group_31_Version\n", encoding="utf-8")
    assert submission_prefix(idea) == "ML_Group_31_Version"
    idea.write_text("kind: ds\n", encoding="utf-8")
    with pytest.raises(KeyError):
        submission_prefix(idea)
