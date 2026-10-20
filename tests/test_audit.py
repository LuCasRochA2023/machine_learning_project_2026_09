"""Tests for project.audit (contract C8 swap rule, design notes 3a/3b audit report)."""

from pathlib import Path

import pandas as pd

from project import audit
from project.config import Settings

SAMPLE = Path(__file__).resolve().parents[1] / "data" / "sample"


def test_audit_sections(tmp_path: Path) -> None:
    out = tmp_path / "clean_audit.md"
    primary = audit.run(SAMPLE, out, Settings())
    text = out.read_text(encoding="utf-8")
    for heading in ("## Anomaly counts", "## Customer overlap", "## Positive rate", "## C8 swap"):
        assert heading in text
    assert primary in {"time", "group"}


def test_choose_primary_swap_rule() -> None:
    assert audit.choose_primary(0.49) == "group"
    assert audit.choose_primary(0.50) == "time"


def test_table_renders_one_markdown_row_per_frame_row() -> None:
    frame = pd.DataFrame(
        {"rows": [3, 5], "rate": [0.25, 0.5]}, index=pd.Index(["a", "b"], name="k")
    )
    assert audit._table(frame).splitlines() == [
        "| k | rows | rate |",
        "|---|---|---|",
        "| a | 3 | 0.2500 |",
        "| b | 5 | 0.5000 |",
    ]
