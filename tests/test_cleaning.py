"""Tests of the notebook's year_spend(), read from its cell; they run in the course environment."""

import ast
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

NOTEBOOK = Path(__file__).resolve().parents[1] / "Group31_RepeatPurchase.ipynb"
TARGET = "repeat_purchase_90d"


def notebook_function(name, namespace):
    """The function name as the notebook defines it, compiled into namespace alone."""
    for cell in json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]:
        source = "".join(cell["source"])
        if cell["cell_type"] == "code" and f"def {name}(" in source:
            tree = ast.parse(source)
            found = [node for node in tree.body if getattr(node, "name", "") == name]
            exec(compile(ast.Module(found, type_ignores=[]), str(NOTEBOOK), "exec"), namespace)
            return namespace[name]
    raise LookupError(f"the notebook defines no {name}()")


@pytest.fixture
def year_spend():
    return notebook_function("year_spend", {})


def purchases(*paid):
    """A history of (customer, date, amount paid) purchases."""
    history = pd.DataFrame(paid, columns=["customer_id", "purchase_date", "Total a Pagar"])
    return history.assign(purchase_date=pd.to_datetime(history["purchase_date"]))


def rows(*counted):
    """Rows to clean, (customer, date, purchases the row counts in its year)."""
    df = pd.DataFrame(counted, columns=["customer_id", "purchase_date", "purchase_count_365d"])
    return df.assign(purchase_date=pd.to_datetime(df["purchase_date"]))


def test_a_purchase_a_full_year_back_counts_and_one_a_day_older_does_not(year_spend):
    history = purchases((1, "2024-01-01", 10.00), (1, "2023-12-31", 20.00))
    out = year_spend(rows((1, "2024-12-31", 1)), history)  # 365 and 366 days back
    assert out.tolist() == [10.00]


def test_a_later_or_same_day_purchase_never_counts(year_spend):
    history = purchases((1, "2024-03-01", 5.25), (1, "2024-06-01", 7.00), (1, "2024-09-01", 9.00))
    out = year_spend(rows((1, "2024-06-01", 1)), history)
    assert out.tolist() == [5.25]


def test_a_year_the_file_holds_only_in_part_stays_missing(year_spend):
    history = purchases((1, "2024-03-01", 5.00), (1, "2024-04-01", 6.00))
    out = year_spend(rows((1, "2024-06-01", 3), (1, "2024-06-01", 2)), history)
    assert np.isnan(out.iloc[0]) and out.iloc[1] == 11.00


def test_a_purchase_without_an_amount_leaves_its_year_unpinned(year_spend):
    history = purchases((1, "2024-03-01", 5.00), (1, "2024-04-01", np.nan))
    out = year_spend(rows((1, "2024-06-01", 2)), history)
    assert np.isnan(out.iloc[0])  # summing what is on file would give 5.00, too little


def test_a_year_without_purchases_sums_to_zero_and_a_customer_without_any_too(year_spend):
    history = purchases((1, "2020-01-01", 5.00))
    out = year_spend(rows((1, "2024-06-01", 0), (2, "2024-06-01", 0)), history)
    assert out.tolist() == [0.0, 0.0]


def test_another_customer_s_purchases_never_count(year_spend):
    history = purchases((1, "2024-05-01", 5.00), (2, "2024-05-01", 70.00))
    out = year_spend(rows((1, "2024-06-01", 1)), history)
    assert out.tolist() == [5.00]


def test_the_sum_is_rounded_to_cents_and_keeps_the_rows_index(year_spend):
    history = purchases((1, "2024-05-01", 0.10), (1, "2024-05-02", 0.20))
    df = rows((1, "2024-06-01", 2), (1, "2024-05-02", 1)).set_axis([7, 3])
    out = year_spend(df, history)
    assert out.index.tolist() == [7, 3] and out.tolist() == [0.30, 0.10]


def test_a_label_in_the_history_never_changes_the_sum(year_spend):
    history = purchases((1, "2024-05-01", 5.00), (1, "2024-05-20", 2.50))
    df = rows((1, "2024-06-01", 2))
    first = year_spend(df, history.assign(**{TARGET: [0, 1]}))
    assert first.equals(year_spend(df, history.assign(**{TARGET: [1, 0]})))
    assert first.equals(year_spend(df, history))
