"""Tests of the notebook's short_gap_share(), read from its cell: a purchase's share of short gaps
reads only the gaps between the customer's purchases dated strictly before it. They run in the
course environment."""

import ast
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

NOTEBOOK = Path(__file__).resolve().parents[1] / "Group31_RepeatPurchase.ipynb"


def notebook_function(name, namespace):
    """The function name as the notebook defines it, compiled into namespace alone."""
    for cell in json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]:
        source = "".join(cell["source"])
        if cell["cell_type"] == "code" and f"def {name}(" in source:
            found = [node for node in ast.parse(source).body if getattr(node, "name", "") == name]
            exec(compile(ast.Module(found, type_ignores=[]), str(NOTEBOOK), "exec"), namespace)
            return namespace[name]
    raise LookupError(f"the notebook defines no {name}()")


@pytest.fixture
def share():
    """short_gap_share() with a horizon of 90 days."""
    return notebook_function("short_gap_share", {"np": np, "pd": pd, "HORIZON_DAYS": 90})


def history(days, ids, customer=1, counts=None):
    """One customer's purchases on these day offsets, sorted by date as the notebook's dated is;
    counts are their prior_purchase_count, by default one more each: no undated purchase between.
    """
    dates = pd.Timestamp("2020-01-01") + pd.to_timedelta(days, unit="D")
    counts = range(len(days)) if counts is None else counts
    columns = {"customer_id": customer, "purchase_date": dates, "ID": ids}
    return pd.DataFrame(columns | {"prior_purchase_count": counts})


def test_only_gaps_before_the_purchase_count(share):
    # gaps 30 (short), 170 (long), 30 (short): the third purchase sees one gap, the fourth two
    got = share(history([0, 30, 200, 230], [11, 12, 13, 14]))
    assert np.isnan(got[11]) and np.isnan(got[12])  # fewer than two earlier purchases
    assert got[13] == 1.0 and got[14] == 0.5


def test_a_purchase_on_the_same_day_is_not_earlier(share):
    # the second and third purchase share a day: neither reads the other
    got = share(history([0, 100, 100, 120], [21, 22, 23, 24]))
    assert np.isnan(got[22]) and np.isnan(got[23])
    assert got[24] == pytest.approx(1 / 2)  # gaps 100 (long) and 0 (short)


def test_a_gap_over_an_undated_purchase_and_one_on_the_horizon(share):
    # the counts jump from 1 to 3: an undated purchase sits between days 30 and 200, so that
    # gap is two gaps the dates cannot split; 200 to 290 is exactly the horizon, so short
    got = share(history([0, 30, 200, 290, 400], [51, 52, 53, 54, 55], counts=[0, 1, 3, 4, 5]))
    assert got[54] == 1.0  # one gap read, 0 to 30, short; 30 to 200 left out
    assert got[55] == 1.0  # 0 to 30 and 200 to 290, both within the horizon


def test_customers_stay_apart(share):
    # every gap of the first customer is short, every gap of the second long
    first, second = history([0, 10, 20], [31, 32, 33], 1), history([0, 200, 400], [41, 42, 43], 2)
    got = share(pd.concat([first, second]))
    assert got[33] == 1.0 and got[43] == 0.0
