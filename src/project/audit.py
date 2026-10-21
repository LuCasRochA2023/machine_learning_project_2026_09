"""Cleaning audit on raw files: the numbers behind design notes 3a/3b (``reports/clean_audit.md``)."""

from __future__ import annotations

import logging
from functools import reduce
from pathlib import Path

import pandas as pd

from project.config import Settings
from project.data import DATE, GROUP, ROW_KEY, TARGET, RawData, clean, load_raw

LOG = logging.getLogger(__name__)
PARTIAL_NULL = ("payment_type", "salesperson", "warehouse", "transport_method", "spend_365d")
TAIL_MONTHS = 6


def _table(frame: pd.DataFrame) -> str:
    """Render a frame as a GitHub markdown table (index becomes the first column)."""
    flat = frame.reset_index()
    head = "| " + " | ".join(str(c) for c in flat.columns) + " |"
    rule = "|" + "---|" * len(flat.columns)
    is_float = pd.api.types.is_float_dtype
    cells = [
        flat[c].map("{:.4f}".format) if is_float(flat[c]) else flat[c].astype(str)
        for c in flat.columns
    ]
    rows = ("| " + reduce(lambda a, b: a + " | " + b, cells) + " |").tolist()
    return "\n".join([head, rule, *rows])


def anomaly_counts(raw: RawData, settings: Settings) -> pd.DataFrame:
    """Count sentinel, negative, all-null and partial-null rows per file.

    Args:
        raw: Validated raw frames.
        settings: Cap and column tables.

    Returns:
        One row per (file, check), columns ``column`` and ``rows``.
    """
    records: list[tuple[str, str, str, int]] = []
    for name, frame in (("train", raw.train), ("test", raw.test)):
        predictors = [c for c in frame.columns if c not in {ROW_KEY, GROUP, TARGET}]
        all_null = frame[predictors].isna().all(axis=1)
        for col in settings.sentinel_columns:
            records.append(
                (name, "sentinel >= cap", col, int((frame[col] >= settings.sentinel_cap).sum()))
            )
        for col in settings.nonneg_columns:
            records.append((name, "negative", col, int((frame[col] < 0).sum())))
        records.append((name, "all-null row", "(all predictors)", int(all_null.sum())))
        partial = frame[list(PARTIAL_NULL)].isna().any(axis=1) & ~all_null
        records.append(
            (
                name,
                "null in payment/salesperson/warehouse/transport/spend_365d",
                "(any)",
                int(partial.sum()),
            )
        )
    return pd.DataFrame(records, columns=["file", "check", "column", "rows"]).set_index("file")


def overlap_stats(raw: RawData) -> dict[str, float]:
    """Train/test customer overlap and clientes join coverage (O(n)).

    Args:
        raw: Raw train, test and clientes frames.

    Returns:
        Customer counts and overlap or coverage shares by name.
    """
    train_ids = set(raw.train[GROUP])
    clientes_ids = set(raw.clientes[GROUP])
    test_in_train = raw.test[GROUP].isin(train_ids)
    return {
        "train_customers": len(train_ids),
        "test_customers": raw.test[GROUP].nunique(),
        "shared_customers": len(train_ids & set(raw.test[GROUP])),
        "test_rows_with_train_customer": float(test_in_train.mean()),
        "clientes_coverage_train": float(raw.train[GROUP].isin(clientes_ids).mean()),
        "clientes_coverage_test": float(raw.test[GROUP].isin(clientes_ids).mean()),
    }


def tail_positive_rate(raw: RawData, settings: Settings) -> pd.DataFrame:
    """Positive rate and row count per month for the last ``TAIL_MONTHS`` train months.

    Args:
        raw: Raw train, test and clientes frames.
        settings: Cleaning settings.

    Returns:
        Frame indexed by month with ``rows`` and ``positive_rate``.
    """
    train = clean(raw.train, settings)
    month = train[DATE].dt.to_period("M")
    by_month = train.groupby(month)[TARGET].agg(rows="size", positive_rate="mean")
    return by_month.tail(TAIL_MONTHS).round(4)


def choose_primary(shared_share: float) -> str:
    """C8 swap rule: fewer than 50 % of test rows with a train customer -> group splitter.

    Args:
        shared_share: Share of test rows whose customer appears in train.

    Returns:
        ``"group"`` or ``"time"``.
    """
    return "group" if shared_share < 0.5 else "time"


def render(raw: RawData, settings: Settings) -> str:
    """Build the markdown audit report for the given raw frames.

    Args:
        raw: Raw train, test and clientes frames.
        settings: Cleaning settings and the configured splitter.

    Returns:
        The report as markdown text.
    """
    stats = overlap_stats(raw)
    primary = choose_primary(stats["test_rows_with_train_customer"])
    lines = [
        "# Clean audit",
        "",
        "## Anomaly counts (raw)",
        "",
        _table(anomaly_counts(raw, settings)),
    ]
    lines += ["", "## Customer overlap and clientes coverage", ""]
    lines += [
        f"- {key}: {value:.4f}" if isinstance(value, float) else f"- {key}: {value}"
        for key, value in stats.items()
    ]
    lines += ["", f"## Positive rate, last {TAIL_MONTHS} train months (after clean)", ""]
    lines += [_table(tail_positive_rate(raw, settings))]
    lines += [
        "",
        "## C8 swap rule",
        "",
        f"- primary splitter by rule: `{primary}` (config default: `{settings.primary_splitter}`)",
    ]
    return "\n".join(lines) + "\n"


def run(data_dir: Path, out: Path, settings: Settings) -> str:
    """Load ``data_dir``, write the audit to ``out`` and return the rule's primary splitter.

    Args:
        data_dir: Directory holding the raw files.
        out: Destination markdown file; parent directories are created.
        settings: Cleaning settings and the configured splitter.

    Returns:
        ``"group"`` or ``"time"`` per the C8 swap rule.
    """
    raw = load_raw(data_dir)
    text = render(raw, settings)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    LOG.info("wrote %s", out)
    return choose_primary(overlap_stats(raw)["test_rows_with_train_customer"])
