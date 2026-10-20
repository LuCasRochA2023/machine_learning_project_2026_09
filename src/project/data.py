"""Load and validate the four raw CSVs (contract C1); cleaning lives in the same module (C2-C4)."""

from __future__ import annotations

import argparse
import logging
import sys
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import pandera.pandas as pa

from project.config import Settings

LOG = logging.getLogger(__name__)

TARGET = "repeat_purchase_90d"
ROW_KEY = "ID"
GROUP = "customer_id"
DATE = "purchase_date"

# train.csv schema (README data dictionary); test = train minus target.
NUMERIC_PREDICTORS: tuple[str, ...] = (
    "Total a Pagar",
    "Total Bruto",
    "Total Liquido",
    "Total Imp_",
    "Total Portes",
    "Total Desc_ Global",
    "Total Desc_ Linha",
    "Custo",
    "N_ Detalhes",
    "invoice_count_current_purchase",
    "days_since_previous_purchase",
    "customer_tenure_days",
    "prior_purchase_count",
    "prior_total_spend",
    "prior_mean_purchase_value",
    "prior_std_purchase_value",
    "prior_min_purchase_value",
    "prior_max_purchase_value",
    "prior_mean_gap_days",
    "prior_std_gap_days",
    "purchase_count_30d",
    "spend_30d",
    "purchase_count_90d",
    "spend_90d",
    "purchase_count_180d",
    "spend_180d",
    "purchase_count_365d",
    "spend_365d",
)
TEXT_PREDICTORS: tuple[str, ...] = (
    "payment_type",
    "salesperson",
    "commercial_zone",
    "transport_method",
    "warehouse",
    "document_series",
    DATE,
)
# clientes.csv schema (README data dictionary)
CLIENTES_COLUMNS: tuple[str, ...] = (
    GROUP,
    "country_or_region",
    "commercial_region",
    "island",
    "municipality",
    "city",
    "postal_area",
    "postal_code",
    "street",
    "address",
    "customer_type",
    "company_name",
    "customer_since_year",
)


@dataclass(frozen=True)
class RawData:
    """The four validated raw frames, as read from disk."""

    train: pd.DataFrame
    test: pd.DataFrame
    clientes: pd.DataFrame
    sample_submission: pd.DataFrame


def _is_numeric(s: pd.Series) -> bool:
    return bool(pd.api.types.is_numeric_dtype(s))


def _is_text(s: pd.Series) -> bool:
    return not pd.api.types.is_numeric_dtype(s)


def _transaction_columns(with_target: bool) -> dict[str, pa.Column]:
    numeric = pa.Check(_is_numeric, name="numeric_kind")
    text = pa.Check(_is_text, name="text_kind")
    cols: dict[str, pa.Column] = {
        c: pa.Column(checks=numeric, nullable=True) for c in NUMERIC_PREDICTORS
    }
    cols.update({c: pa.Column(checks=text, nullable=True) for c in TEXT_PREDICTORS})
    cols[GROUP] = pa.Column(int, nullable=False)
    cols[ROW_KEY] = pa.Column(int, unique=True, nullable=False)
    cols["random_noise"] = pa.Column(checks=numeric, nullable=True)
    if with_target:
        cols[TARGET] = pa.Column(int, pa.Check.isin([0, 1]), nullable=False)
    return cols


TRAIN_SCHEMA = pa.DataFrameSchema(_transaction_columns(with_target=True), strict=True)
TEST_SCHEMA = pa.DataFrameSchema(_transaction_columns(with_target=False), strict=True)
SUBMISSION_SCHEMA = pa.DataFrameSchema(
    {
        ROW_KEY: pa.Column(int, unique=True, nullable=False),
        TARGET: pa.Column(int, pa.Check.isin([0, 1]), nullable=False),
    },
    strict=True,
    ordered=True,
)
CLIENTES_SCHEMA = pa.DataFrameSchema(
    {
        **{c: pa.Column(nullable=True) for c in CLIENTES_COLUMNS},
        GROUP: pa.Column(int, unique=True, nullable=False),
    },
    strict=True,
)


def load_raw(data_dir: Path) -> RawData:
    """Read ``train/test/clientes/sample_submission.csv`` and validate each with pandera.

    Complexity: O(n) in the total number of cells.

    Args:
        data_dir: Directory holding the four CSV files.

    Returns:
        The four validated frames.

    Raises:
        FileNotFoundError: if a file is missing.
        pandera.errors.SchemaErrors: listing every failing column and check.
    """
    data_dir = Path(data_dir)
    frames = {name: pd.read_csv(data_dir / f"{name}.csv") for name in _FILES}
    for name, schema in _FILES.items():
        frames[name] = schema.validate(frames[name], lazy=True)
        LOG.info("loaded %s: %d rows x %d cols", name, *frames[name].shape)
    return RawData(**frames)


_RULE1_COLUMNS = ("prior_mean_purchase_value", "prior_max_purchase_value")


def _consistency_rules(frame: pd.DataFrame, tol: float) -> pd.DataFrame:
    """R3 rules 1, 2a, 2b on a copy of ``frame``; masked values stay NaN.

    Rule 1: ``prior_mean/max_purchase_value`` above ``prior_total_spend * tol`` with a prior
    purchase -> NaN. Rule 2a: no purchase in 365 d -> ``spend_365d = 0``. Rule 2b: a non-null
    ``spend_365d`` outside ``[spend_180d, prior_total_spend * tol]`` -> NaN. O(n).
    """
    out = frame.copy()
    if "prior_total_spend" not in out:
        return out  # reduced frame without the anchor column: no rule applies
    cap = out["prior_total_spend"] * tol
    if "prior_purchase_count" in out:
        repeat = out["prior_purchase_count"] > 0
        for col in [c for c in _RULE1_COLUMNS if c in out]:
            out[col] = out[col].mask(repeat & (out[col] > cap))
    if "spend_365d" not in out:
        return out
    if "purchase_count_365d" in out:
        out["spend_365d"] = out["spend_365d"].mask(out["purchase_count_365d"] == 0, 0.0)
    if "spend_180d" in out:
        spend = out["spend_365d"]
        out["spend_365d"] = spend.mask((spend < out["spend_180d"]) | (spend > cap))
    return out


def clean(frame: pd.DataFrame, settings: Settings) -> pd.DataFrame:
    """Apply the row-wise cleaning rules of design note 3b; identical for train and test.

    Drops rows whose predictors are all null (counted on the raw frame, before any rule can
    create NaN), parses ``purchase_date``, turns sentinels (>= ``sentinel_cap``) and negatives
    in the C4 columns into NaN, then applies the R3 consistency rules (``_consistency_rules``).
    The caller's frame is not mutated and the original index is kept. O(n) in the cells.

    Args:
        frame: A raw train or test frame.
        settings: Provides the cap, the column tables and the consistency tolerance.

    Returns:
        A new frame.
    """
    predictors = [c for c in frame.columns if c not in {ROW_KEY, GROUP, TARGET}]
    out = frame.loc[~frame[predictors].isna().all(axis=1)].copy()
    out[DATE] = pd.to_datetime(out[DATE], errors="coerce")
    sentinel = list(settings.sentinel_columns)
    out[sentinel] = out[sentinel].mask(out[sentinel] >= settings.sentinel_cap)
    negative = list(settings.nonneg_columns)
    out[negative] = out[negative].mask(out[negative] < 0)
    out = _consistency_rules(out, settings.consistency_tolerance)
    LOG.info("clean: %d -> %d rows", len(frame), len(out))
    return out


_FILES = {
    "train": TRAIN_SCHEMA,
    "test": TEST_SCHEMA,
    "clientes": CLIENTES_SCHEMA,
    "sample_submission": SUBMISSION_SCHEMA,
}


def main(argv: list[str] | None = None) -> int:
    """CLI: write the cleaning audit (``python -m project.data``, Makefile ``data``)."""
    from project.audit import run  # local import: audit imports this module

    settings = Settings()
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("--data", type=Path, default=settings.raw_dir)
    parser.add_argument("--out", type=Path, default=settings.reports_dir / "clean_audit.md")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    primary = run(args.data, args.out, settings)
    LOG.info("C8 swap rule -> primary splitter: %s", primary)
    return 0


if __name__ == "__main__" and "ipykernel" not in sys.modules:  # skipped when inlined
    raise SystemExit(main())
