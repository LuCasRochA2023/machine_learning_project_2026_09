"""Build ``data/sample/`` from ``data/raw/`` (design note 3b sample table, contract C1/C13 fixtures).

Keeps all of ``test.csv`` and ``sample_submission.csv``, a seeded customer-grouped subset of
``train.csv`` that holds every C2-C4 anomaly, both classes and >= 24 months spanning the earliest
and latest train year, and the ``clientes.csv`` rows of the sampled and test customers. The total
is asserted <= 1 048 576 B. Text is copied verbatim (all columns read as ``str``).

Run: ``uv run python scripts/make_sample.py --raw data/raw --out data/sample``
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from project.config import Settings

LOG = logging.getLogger("make_sample")
BYTES_CAP = 1_048_576
SAFETY_BYTES = 8_192  # head-room for CRLF conversion of ~3k lines on checkout
GROUP, TARGET, ROW_KEY, DATE = "customer_id", "repeat_purchase_90d", "ID", "purchase_date"
NON_PREDICTORS = (ROW_KEY, GROUP, TARGET)
CO_MISSING = ("payment_type", "salesperson", "warehouse", "transport_method", "spend_365d")
MIN_MONTHS = 24


def _read(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def _csv_lines(frame: pd.DataFrame, header: bool) -> list[str]:
    return frame.to_csv(header=header, index=False, lineterminator="\n").splitlines()


def _line_bytes(frame: pd.DataFrame) -> pd.Series:
    """Serialised size in bytes of every row (newline included); O(n)."""
    sizes = [len(s.encode("utf-8")) + 1 for s in _csv_lines(frame, header=False)]
    return pd.Series(sizes, index=frame.index)


def _file_bytes(frame: pd.DataFrame) -> int:
    return len(frame.to_csv(index=False, lineterminator="\n").encode("utf-8"))


def anomaly_masks(train: pd.DataFrame, settings: Settings) -> dict[str, pd.Series]:
    """Return one boolean row mask per requirement the sample must satisfy.

    Args:
        train: Raw train frame read as strings.
        settings: Provides the sentinel cap and the sentinel / non-negative column tables.

    Returns:
        Mapping requirement name -> row mask.
    """
    predictors = [c for c in train.columns if c not in NON_PREDICTORS]
    all_null = (train[predictors] == "").all(axis=1)
    masks: dict[str, pd.Series] = {}
    for col in settings.sentinel_columns:
        masks["sentinel:" + col] = (
            pd.to_numeric(train[col], errors="coerce") >= settings.sentinel_cap
        )
    for col in settings.nonneg_columns:
        masks["negative:" + col] = pd.to_numeric(train[col], errors="coerce") < 0
    masks["all_null"] = all_null
    # on raw train, nulls outside the all-null block are scattered, never all five at once
    masks["partial_null"] = (train[list(CO_MISSING)] == "").any(axis=1) & ~all_null
    year = train[DATE].str[:4]
    known = year[year != ""]
    masks["year_min"] = year == known.min()
    masks["year_max"] = year == known.max()
    for cls in ("0", "1"):
        masks["class:" + cls] = train[TARGET] == cls
    return masks


def required_customers(train: pd.DataFrame, masks: dict[str, pd.Series]) -> list[str]:
    """Pick, per requirement, the customer with the fewest train rows holding it.

    Raises:
        ValueError: if a requirement has no row in train.
    """
    size = train.groupby(GROUP).size()
    picked: list[str] = []
    for name, mask in masks.items():
        owners = train.loc[mask, GROUP].unique()
        if len(owners) == 0:
            raise ValueError(f"make_sample: requirement {name!r} is absent from train")
        picked.append(str(size.loc[owners].sort_values(kind="stable").index[0]))
    return list(dict.fromkeys(picked))


def select_customers(
    train: pd.DataFrame,
    clientes: pd.DataFrame,
    test_customers: set[str],
    budget: int,
    settings: Settings,
) -> list[str]:
    """Choose train customers: required ones first, then seeded random growth to the budget.

    Args:
        train: Raw train frame (strings).
        clientes: Raw clientes frame (strings).
        test_customers: ``customer_id`` values in test (their clientes rows are always kept).
        budget: Bytes left for the train and clientes files together.
        settings: Provides the seed and the anomaly tables.

    Returns:
        Selected ``customer_id`` list (required first).

    Raises:
        ValueError: if the required customers alone exceed the budget.
    """
    row_cost = _line_bytes(train).groupby(train[GROUP]).sum()
    cl_cost = _line_bytes(clientes).set_axis(clientes[GROUP])
    cl_cost = cl_cost[~cl_cost.index.isin(test_customers)]
    cost = row_cost.add(cl_cost.reindex(row_cost.index).fillna(0)).astype(int)
    chosen = required_customers(train, anomaly_masks(train, settings))
    spent = int(cost.loc[chosen].sum())
    if spent > budget:
        raise ValueError(f"make_sample: required customers need {spent} B > budget {budget} B")
    rng = np.random.default_rng(settings.seed)
    for cid in rng.permutation(cost.index.to_numpy()):
        if cid not in chosen and spent + cost.loc[cid] <= budget:
            chosen.append(str(cid))
            spent += int(cost.loc[cid])
    return chosen


def build(raw: Path, out: Path, settings: Settings) -> dict[str, int]:
    """Write the four sample files and return rows per file.

    Args:
        raw: Directory with the four raw CSVs.
        out: Target directory (created).
        settings: Seed and anomaly tables.

    Returns:
        Mapping file name -> row count.

    Raises:
        ValueError: if the total exceeds the byte cap or the sample misses a requirement.
    """
    train, test = _read(raw / "train.csv"), _read(raw / "test.csv")
    clientes, sub = _read(raw / "clientes.csv"), _read(raw / "sample_submission.csv")
    budget = BYTES_CAP - SAFETY_BYTES - _file_bytes(test) - _file_bytes(sub)
    budget -= len(_csv_lines(train.head(0), header=True)[0]) + 1
    budget -= len(_csv_lines(clientes.head(0), header=True)[0]) + 1
    test_customers = set(test[GROUP])
    budget -= int(_line_bytes(clientes)[clientes[GROUP].isin(test_customers)].sum())
    keep = select_customers(train, clientes, test_customers, budget, settings)
    s_train = train[train[GROUP].isin(keep)]
    s_clientes = clientes[clientes[GROUP].isin(set(keep) | test_customers)]
    months = s_train[DATE].str[:7]
    if months[months != ""].nunique() < MIN_MONTHS:
        raise ValueError(f"make_sample: fewer than {MIN_MONTHS} distinct months in the sample")
    out.mkdir(parents=True, exist_ok=True)
    frames = {"train": s_train, "test": test, "clientes": s_clientes, "sample_submission": sub}
    for name, frame in frames.items():
        frame.to_csv(out / (name + ".csv"), index=False, lineterminator="\n")
    total = sum(p.stat().st_size for p in out.glob("*.csv"))
    if total > BYTES_CAP:
        raise ValueError(f"make_sample: {total} B > {BYTES_CAP} B")
    LOG.info("sample: %d B total", total)
    return {name: len(frame) for name, frame in frames.items()}


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=Path("data/raw"))
    parser.add_argument("--out", type=Path, default=Path("data/sample"))
    args = parser.parse_args(argv)
    rows = build(args.raw, args.out, Settings())
    LOG.info("rows per file: %s", rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
