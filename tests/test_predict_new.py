"""Tests of the notebook's predict_new(), read from its cell; they run in the course environment."""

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


class Fixed:
    """A model whose probability of a repeat is the row's column p."""

    def predict_proba(self, X):
        return np.column_stack([1 - X["p"], X["p"]])


@pytest.fixture
def predict(tmp_path):
    """predict_new() with the submission's order 3, 1, 2 and inputs() passing rows through."""
    submission = pd.DataFrame({"ID": [3, 1, 2], TARGET: [0, 0, 0]})
    submission.to_csv(tmp_path / "sample_submission.csv", index=False)
    namespace = {"pd": pd, "np": np, "DATA_PATH": tmp_path, "TARGET": TARGET}
    namespace["inputs"] = lambda rows: rows.drop(columns="ID")
    return notebook_function("predict_new", namespace)


def test_the_submission_order_and_the_cutoff(predict):
    rows = pd.DataFrame({"ID": [1, 2, 3], "p": [0.2, 0.5, 0.7]})
    out = predict(Fixed(), 0.5, rows, ["p"])
    assert out["ID"].tolist() == [3, 1, 2]  # sample_submission.csv's order, not the rows'
    assert out[TARGET].tolist() == [1, 0, 1]  # a probability equal to the cutoff predicts 1
    assert list(out.columns) == ["ID", TARGET] and out[TARGET].isin([0, 1]).all()


@pytest.mark.parametrize("ids", [[1, 2], [1, 2, 3, 4], [1, 1, 2]])
def test_ids_that_differ_from_the_submission_are_refused(predict, ids):
    rows = pd.DataFrame({"ID": ids, "p": np.linspace(0.1, 0.9, len(ids))})
    with pytest.raises(AssertionError, match="IDs differ"):
        predict(Fixed(), 0.5, rows, ["p"])


def test_a_missing_probability_is_refused(predict):
    rows = pd.DataFrame({"ID": [1, 2, 3], "p": [0.2, np.nan, 0.7]})
    with pytest.raises(AssertionError, match="no probability"):
        predict(Fixed(), 0.5, rows, ["p"])
