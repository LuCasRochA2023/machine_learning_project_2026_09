"""Tests of the notebook's benchmark, read from its cells, on small time-ordered data; they run in
the course environment."""

import ast
import json
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.feature_selection import RFE, RFECV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, TunedThresholdClassifierCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

NOTEBOOK = Path(__file__).resolve().parents[1] / "Group31_RepeatPurchase.ipynb"
sys.path.insert(0, str(NOTEBOOK.parent))  # the course file the cells import sits beside it
# What the tests read from the notebook: the benchmark, its table, its steps and what they call
SHARED = {
    *("TAIL", "CUTOFFS", "MIN_INNER_ROWS", "MIN_INNER_FOLDS", "PREDICTIONS", "PARTS", "MAX_ITER"),
    *("kept_inner", "full_name", "searched", "scored", "graded", "benchmark", "summary", "compare"),
    "table",
    *("Recipe", "Clamp", "candidate", "redundant", "importance", "Selection"),
}


def defines(node, names):
    """Whether a cell's top-level statement defines one of names: a function or a class by its own
    statement, a constant by an assignment to an upper-case name alone."""
    if isinstance(node, ast.FunctionDef | ast.ClassDef):
        return node.name in names
    targets = node.targets if isinstance(node, ast.Assign) else []
    found = {t.id for t in targets if isinstance(t, ast.Name) and t.id.isupper()}
    return bool(found) and len(found) == len(targets) and found <= names


def notebook_part(names):
    """The notebook's imports and its definitions of names, run in cell order as one module, which
    sys.modules holds like an imported module."""
    part = sys.modules.setdefault("group31_notebook", types.ModuleType("group31_notebook"))
    for cell in json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]:
        if cell["cell_type"] == "code":
            body = ast.parse("".join(cell["source"])).body
            imports = (ast.Import, ast.ImportFrom)
            found = [node for node in body if isinstance(node, imports) or defines(node, names)]
            exec(compile(ast.Module(found, type_ignores=[]), str(NOTEBOOK), "exec"), vars(part))
    missing = sorted(names - set(vars(part)))
    assert not missing, f"the notebook defines no {missing}"
    return part


bench = notebook_part(SHARED)

ROWS = 2400  # with three inner folds per fold, the floor of 150 drops fold 1's first one only
OFFSET = 100  # rows before every training set, so a fold's own positions differ from the table's
COLUMNS = ["x1", "x2"]
FOLDS = [(np.arange(100), np.arange(100, 150))] * 5  # validation / training rows = 0.5 in each
KEEP = "preprocessor__select__n_features_to_select"  # how many columns the recipe's RFE keeps
SELECTED = {KEEP: [1, 2]}
SIZE = "preprocessor__select__size"  # how many columns the notebook's selection keeps
MONEY = ("spend_365d", "spend_180d", "prior_total_spend")  # the clamped value and its bounds
GATE = np.round(np.linspace(0.05, 0.95, 91), 2)  # the 2x2 gate's cutoffs: a grid of one's own


def expanding(n, k, gap):
    """k expanding folds over positions 0 to n - 1, a gap before each validation block."""
    size = n // (k + 1)
    return [
        (np.arange(size * i - gap), np.arange(size * i, size * (i + 1))) for i in range(1, k + 1)
    ]


def kept(folds, floor=bench.MIN_INNER_ROWS):
    """The inner folds the floor keeps, picked by hand."""
    return [(fit, score) for fit, score in folds if len(fit) >= floor]


def selecting(selector=RFE):
    """A recipe that reads the labels: scaling, then RFE with logistic regression."""
    return Pipeline([("scale", StandardScaler()), ("select", selector(LogisticRegression()))])


@pytest.fixture(scope="module")
def data():
    """Rows in time order: two columns that predict y, one that no candidate reads, and y."""
    draws = np.random.default_rng(0)
    X = pd.DataFrame(draws.normal(size=(ROWS, 3)), columns=[*COLUMNS, "unread"])
    y = pd.Series((X["x1"] + 0.5 * X["x2"] + draws.normal(size=ROWS) > -0.3).astype(int))
    splits = [(t + OFFSET, v + OFFSET) for t, v in expanding(ROWS - OFFSET, 3, 50)]
    return X, y, splits, [expanding(len(train), 3, 10) for train, _ in splits]


def logistic(X, y, splits, inner, **options):
    """The benchmark of logistic regression on the two predicting columns."""
    return bench.benchmark(
        StandardScaler(), LogisticRegression(), COLUMNS, X, y, splits, inner, **options
    )


def same(a, b):
    """Two results are equal: every score, and every fold's labels and probabilities."""
    scores = [column for column in a if column not in bench.PREDICTIONS]
    pd.testing.assert_frame_equal(a[scores], b[scores])
    for name in bench.PREDICTIONS:
        assert all(np.array_equal(x, z) for x, z in zip(a[name], b[name], strict=True))


def test_one_row_per_fold(data):
    X, y, splits, inner = data
    result = logistic(X, y, splits, inner)
    assert list(result.columns) == ["cutoff", "F1", "always-1 F1", "ROC AUC", *bench.PREDICTIONS]
    assert list(result.index) == [1, 2, 3] and result.index.name == "fold"
    assert result["cutoff"].isin(bench.CUTOFFS).all()
    share = np.array([y.iloc[valid].mean() for _, valid in splits])
    assert np.allclose(result["always-1 F1"], 2 * share / (1 + share))


def test_each_fold_returns_its_labels_and_probabilities(data):
    X, y, splits, inner = data
    result = logistic(X, y, splits, inner)
    for fold, (_, valid) in enumerate(splits, start=1):
        labels, p = result.loc[fold, "labels"], result.loc[fold, "probabilities"]
        predicted = (p >= result.loc[fold, "cutoff"]).astype(int)
        assert np.array_equal(labels, y.iloc[valid].to_numpy())
        assert result.loc[fold, "F1"] == f1_score(labels, predicted)
        assert result.loc[fold, "ROC AUC"] == roc_auc_score(labels, p)


def test_the_cutoff_tool_on_the_kept_inner_folds(data):
    X, y, splits, inner = data
    result = logistic(X, y, splits, inner)
    for fold, ((train, valid), folds) in enumerate(zip(splits, inner, strict=True), start=1):
        candidate = bench.PreparedEstimator(StandardScaler(), LogisticRegression())
        tool = TunedThresholdClassifierCV(
            candidate, scoring="f1", thresholds=bench.CUTOFFS, cv=kept(folds)
        ).fit(X[COLUMNS].iloc[train], y.iloc[train])
        truth, predicted = y.iloc[valid], tool.predict(X[COLUMNS].iloc[valid])
        assert result.loc[fold, "cutoff"] == tool.best_threshold_
        assert result.loc[fold, "F1"] == f1_score(truth, predicted)


def test_no_label_after_a_fold_s_training_rows_is_read(data):
    X, y, splits, inner = data
    later = np.arange(ROWS) > splits[0][0].max()
    before = logistic(X, y, splits, inner)
    after = logistic(X, y.where(~later, 1 - y), splits, inner)
    assert after.loc[1, "cutoff"] == before.loc[1, "cutoff"]
    assert np.array_equal(after.loc[1, "probabilities"], before.loc[1, "probabilities"])
    # The same probabilities ranked against flipped labels: ROC AUC turns into 1 - AUC
    assert after.loc[1, "ROC AUC"] == pytest.approx(1 - before.loc[1, "ROC AUC"])


def test_the_floor_drops_small_inner_folds(data):
    X, y, splits, inner = data
    by_hand = [kept(folds) for folds in inner]
    assert [len(folds) for folds in by_hand] == [2, 3, 3]
    same(logistic(X, y, splits, inner), logistic(X, y, splits, by_hand, floor=0))
    with pytest.raises(AssertionError, match="inner folds"):
        logistic(X, y, splits, inner, floor=300)


def test_only_the_column_set_is_read(data):
    X, y, splits, inner = data
    scrambled = X.assign(unread=np.random.default_rng(1).permutation(X["unread"].to_numpy()))
    same(logistic(X, y, splits, inner), logistic(scrambled, y, splits, inner))


def test_the_cutoff_grid():
    grid = bench.CUTOFFS
    assert np.all(np.diff(grid) > 0)  # the tool interpolates along it and keeps the lowest on a tie
    assert grid[0] == pytest.approx(1e-6) and grid[-1] == pytest.approx(1 - 1e-6)
    assert set(np.round(np.arange(1, 100) / 100, 2)) <= set(grid)  # the steps of 0.01
    assert len(grid) == 99 + 2 * 12  # three log-spaced points per decade on each side


def test_a_grid_given_as_cutoff_is_searched(data):
    X, y, splits, inner = data
    result = logistic(X, y, splits, inner, cutoff=GATE)
    assert result["cutoff"].isin(GATE).all()
    for fold, ((train, _), folds) in enumerate(zip(splits, inner, strict=True), start=1):
        candidate = bench.PreparedEstimator(StandardScaler(), LogisticRegression())
        tool = TunedThresholdClassifierCV(
            candidate, scoring="f1", thresholds=GATE, cv=kept(folds)
        ).fit(X[COLUMNS].iloc[train], y.iloc[train])
        assert result.loc[fold, "cutoff"] == tool.best_threshold_


def test_a_fixed_cutoff(data):
    X, y, splits, inner = data
    result = logistic(X, y, splits, inner, cutoff=0.5)
    assert (result["cutoff"] == 0.5).all()
    for fold, (train, valid) in enumerate(splits, start=1):
        model = bench.PreparedEstimator(StandardScaler(), LogisticRegression())
        model.fit(X[COLUMNS].iloc[train], y.iloc[train])
        p = model.predict_proba(X[COLUMNS].iloc[valid])[:, 1]
        assert result.loc[fold, "F1"] == f1_score(y.iloc[valid], (p >= 0.5).astype(int))


def test_a_grid_value_then_the_cutoff_on_the_same_inner_folds(data):
    X, y, splits, inner = data
    tree, alphas = DecisionTreeClassifier(random_state=0), [0.02, 0.005, 0.0]
    result = bench.benchmark(
        StandardScaler(), tree, COLUMNS, X, y, splits, inner, grid={"ccp_alpha": alphas}
    )
    scores = ["cutoff", "F1", "always-1 F1", "ROC AUC", "ccp_alpha"]
    assert list(result.columns) == [*scores, *bench.PREDICTIONS]
    for fold, ((train, _), folds) in enumerate(zip(splits, inner, strict=True), start=1):
        fit_X, fit_y = X[COLUMNS].iloc[train], y.iloc[train]
        candidate = bench.PreparedEstimator(StandardScaler(), tree)
        grid = {"estimator__ccp_alpha": alphas}
        # scikit-learn's GridSearchCV fits each setting whole: the course search's choice
        search = GridSearchCV(candidate, grid, scoring="roc_auc", cv=kept(folds), refit=False)
        best = clone(candidate).set_params(**search.fit(fit_X, fit_y).best_params_)
        tool = TunedThresholdClassifierCV(
            best, scoring="f1", thresholds=bench.CUTOFFS, cv=kept(folds)
        ).fit(fit_X, fit_y)
        assert result.loc[fold, "ccp_alpha"] == best.estimator.ccp_alpha
        assert result.loc[fold, "cutoff"] == tool.best_threshold_


def test_the_cutoff_tool_gets_the_kept_folds_and_a_model_without_folds(data, monkeypatch):
    X, y, splits, inner = data
    handed, folds = [], []

    class Watched(TunedThresholdClassifierCV):
        def fit(self, X, y, **params):
            handed.append(self.estimator.get_params())
            folds.append(len(self.cv))
            return super().fit(X, y, **params)

    monkeypatch.setattr(bench, "TunedThresholdClassifierCV", Watched)
    tree = DecisionTreeClassifier(random_state=0)
    bench.benchmark(StandardScaler(), tree, COLUMNS, X, y, splits, inner, grid={"max_depth": [2]})
    assert folds == [2, 3, 3]  # the floor of 150 drops fold 1's first inner fold, and only it
    assert not [name for params in handed for name in params if name.split("__")[-1] == "cv"]


def selection(X, y, splits, inner, selector=RFE):
    """Logistic regression after the selecting recipe, RFE's size searched on the inner folds."""
    columns, model = [*COLUMNS, "unread"], LogisticRegression()
    return bench.benchmark(selecting(selector), model, columns, X, y, splits, inner, grid=SELECTED)


def test_a_recipe_setting_is_searched_on_the_inner_folds(data):
    X, y, splits, inner = data
    columns = [*COLUMNS, "unread"]
    result = selection(X, y, splits, inner)
    assert result[KEEP].isin(SELECTED[KEEP]).all()
    for fold, ((train, _), folds) in enumerate(zip(splits, inner, strict=True), start=1):
        candidate = bench.PreparedEstimator(selecting(), LogisticRegression())
        search = GridSearchCV(candidate, SELECTED, scoring="roc_auc", cv=kept(folds), refit=False)
        search.fit(X[columns].iloc[train], y.iloc[train])
        assert result.loc[fold, KEEP] == search.best_params_[KEEP]


SEEN = []  # the rows of every fit of WatchedRFE, by y's labels


class WatchedRFE(RFE):
    """RFE that notes the rows of each fit."""

    def fit(self, X, y, **params):
        SEEN.append(frozenset(y.index))
        return super().fit(X, y, **params)


def test_the_selection_fits_on_inner_and_outer_training_rows_only(data):
    X, y, splits, inner = data
    SEEN.clear()
    selection(X, y, splits[:1], inner[:1], WatchedRFE)
    train = splits[0][0]  # table positions, which are y's labels
    allowed = {frozenset(train[fit]) for fit, _ in kept(inner[0])} | {frozenset(train)}
    assert set(SEEN) == allowed  # each kept inner fold's training rows, and the refit's


def test_a_searched_selection_reads_no_label_after_the_fold(data):
    X, y, splits, inner = data
    later = np.arange(ROWS) > splits[0][0].max()
    # Later labels follow the column earlier rows ignore: a selection reading them would favour it
    driven = y.where(~later, (X["unread"] > 0).astype(int))
    before, after = (selection(X, labels, splits, inner) for labels in (y, driven))
    assert after.loc[1, KEEP] == before.loc[1, KEEP]
    assert after.loc[1, "cutoff"] == before.loc[1, "cutoff"]
    assert np.array_equal(after.loc[1, "probabilities"], before.loc[1, "probabilities"])


def test_a_part_that_cuts_its_own_folds_is_refused(data):
    X, y, splits, inner = data
    recipe = Pipeline([("scale", StandardScaler()), ("select", RFECV(LogisticRegression(), cv=3))])
    with pytest.raises(AssertionError, match="its own folds"):
        bench.benchmark(recipe, LogisticRegression(), COLUMNS, X, y, splits, inner)


def test_summary_by_hand():
    # Fold 1 at 0.5 predicts 1, 1, 0, 1 and fold 2 at 0.3 predicts 0, 1, 1. ROC AUC: fold 1's one
    # non-repeat (0.6) ranks below 2 of its 3 repeats, 2/3; fold 2's (0.5) above both, 0.
    result = pd.DataFrame(
        {
            "cutoff": [0.5, 0.3],
            "F1": [2 / 3, 1 / 2],
            "always-1 F1": [6 / 7, 4 / 5],
            "ROC AUC": [2 / 3, 0.0],
            "labels": [np.array([1, 0, 1, 1]), np.array([1, 1, 0])],
            "probabilities": [np.array([0.9, 0.6, 0.4, 0.7]), np.array([0.2, 0.35, 0.5])],
        }
    )
    row = bench.summary(result)
    assert set(row) == {"mean F1", "always-1 mean", "ROC AUC", "predicted 1"}  # what table() reads
    assert row["mean F1"] == pytest.approx(7 / 12)
    assert row["always-1 mean"] == pytest.approx((6 / 7 + 4 / 5) / 2)
    assert row["ROC AUC"] == pytest.approx(1 / 3)
    assert row["predicted 1"] == pytest.approx((3 / 4 + 2 / 3) / 2)


def test_compare_by_hand():
    # Gains 0.01 to 0.05: mean 0.03, s^2 = 0.00025, t = 0.03 / sqrt((1/5 + 0.5) s^2)
    result = bench.compare([0.71, 0.72, 0.73, 0.74, 0.75], [0.70] * 5, FOLDS)
    assert result["mean gain"] == pytest.approx(0.03)
    assert result["SD"] == pytest.approx(np.sqrt(0.00025))
    assert result["t"] == pytest.approx(0.03 / np.sqrt(0.7 * 0.00025))
    assert result["p"] == pytest.approx(11 / 128)  # Student's t with 4 degrees of freedom, exact
    assert result["folds up"] == 5


def test_compare_shrinks_the_plain_paired_t():
    a, b = [0.74, 0.70, 0.73, 0.75, 0.72], [0.71, 0.71, 0.70, 0.72, 0.70]
    gain = np.subtract(a, b)
    plain = gain.mean() / (gain.std(ddof=1) / np.sqrt(5))
    result = bench.compare(a, b, FOLDS)
    assert result["t"] == pytest.approx(plain * np.sqrt(0.2 / 0.7))
    assert result["folds up"] == 4


def test_compare_takes_the_share_from_the_folds():
    # validation / training rows: 50 / 100 and 50 / 200, mean 0.375; gains 0.02 and 0.05
    folds = [(np.arange(100), np.arange(100, 150)), (np.arange(200), np.arange(200, 250))]
    result = bench.compare([0.72, 0.75], [0.70, 0.70], folds)
    assert result["t"] == pytest.approx(0.035 / np.sqrt((1 / 2 + 0.375) * 0.00045))


def test_compare_swapped():
    a, b = [0.71, 0.72, 0.73, 0.74, 0.75], [0.70] * 5
    forward, backward = bench.compare(a, b, FOLDS), bench.compare(b, a, FOLDS)
    assert backward["mean gain"] == pytest.approx(-forward["mean gain"])
    assert backward["p"] == pytest.approx(forward["p"])
    assert backward["folds up"] == 0


def test_compare_equal_scores():
    result = bench.compare([0.7] * 5, [0.7] * 5, FOLDS)
    assert result["mean gain"] == 0 and result["folds up"] == 0
    assert np.isnan(result["t"]) and np.isnan(result["p"])


def test_compare_needs_one_score_per_fold():
    with pytest.raises(AssertionError, match="one score per fold"):
        bench.compare([0.7] * 4, [0.7] * 4, FOLDS)


def test_compare_needs_the_folds_in_the_same_order():
    a = pd.Series([0.71, 0.72, 0.73, 0.74, 0.75], index=range(1, 6))
    with pytest.raises(AssertionError, match="different orders"):
        bench.compare(a, a.iloc[::-1], FOLDS)


@pytest.fixture(scope="module")
def purchases():
    """Spend columns that keep the notebook's third relation, a 0/1 flag, a normal column and a
    category column; the first ten spend_365d values and five levels were not recorded."""
    draws, n = np.random.default_rng(3), 400
    half = draws.exponential(100, n)
    total = half + draws.exponential(300, n)
    year = half + draws.uniform(0, 1, n) * (total - half)
    X = pd.DataFrame({"spend_365d": year, "spend_180d": half, "prior_total_spend": total})
    X = X.assign(flag=draws.integers(0, 2, n), even=draws.normal(size=n))
    X["level"] = draws.choice(["a", "b", "c"], n).astype(object)
    X.loc[:9, "spend_365d"], X.loc[10:14, "level"] = np.nan, np.nan
    return X


def test_the_recipe_learns_its_steps_on_its_own_rows(purchases):
    X = purchases
    recipe = bench.Recipe(skew=1, blank="mode", scaler="standard").fit(X)
    money = list(MONEY)
    assert recipe.logged_ == money  # skewed; the flag and the normal column not
    assert recipe.helper_.recipe["log1p"] == money  # what the course helper was handed
    assert recipe.learned_ == {"log1p columns": 3, "numeric columns": 5}
    assert recipe.sources_ == ["level"] * 3 + money + ["flag", "even"]
    numbers = X.drop(columns="level").fillna(X.median(numeric_only=True))  # the training median
    numbers[money] = np.log1p(numbers[money])
    scaled = ((numbers - numbers.mean()) / numbers.std(ddof=0)).to_numpy()
    dummies = pd.get_dummies(X["level"].fillna(X["level"].mode()[0])).to_numpy(float)
    assert np.allclose(recipe.transform(X), np.column_stack([dummies, scaled]))  # levels first


def test_a_blank_level_of_its_own_and_every_level_as_text(purchases):
    X = purchases
    recipe = bench.Recipe(skew=np.inf, blank="own level", scaler="none").fit(X)
    assert recipe.sources_ == ["level"] * 4 + list(X.columns.drop("level"))  # a, b, c, (missing)
    own = recipe.transform(X)[:, 0]  # "(missing)" sorts before the letters
    assert own.tolist() == X["level"].isna().astype(float).tolist()
    frame = pd.DataFrame({"month": pd.Categorical([1, 12, 2]), "region": ["x", None, "y"]})
    text = bench.Recipe(skew=np.inf, blank="own level", scaler="none").fit(frame.assign(even=0.5))
    # Integer levels become text, which sorts "12" before "2"; a blank becomes a level of its own
    found = [list(levels) for levels in text.helper_.encoder_.categories_]
    assert found == [["1", "12", "2"], ["(missing)", "x", "y"]]


def test_log1p_sets_a_negative_value_to_zero_first():
    X = pd.DataFrame({"money": [-2.0, 0.0, 3.0, 10.0, 100.0], "even": [-2.0, -1.0, 0.0, 1.0, 2.0]})
    recipe = bench.Recipe(skew=1, blank="mode", scaler="none").fit(X)
    assert recipe.logged_ == ["money"]  # skewed; the symmetric column not
    assert recipe.transform(X)[0].tolist() == [0.0, -2.0]  # log1p(0) is 0; the other stays
    assert X.loc[0, "money"] == -2.0  # the input stays as it was


def test_the_clamp_bounds_only_the_values_not_recorded(purchases):
    X = purchases
    clamp = bench.Clamp(MONEY).fit(X)
    held = clamp.transform(X)
    low, high = X.loc[:9, "spend_180d"], X.loc[:9, "prior_total_spend"]
    median = X["spend_365d"].median()
    assert np.allclose(held.loc[:9, "spend_365d"], np.clip(median, low, high))
    assert held.loc[10:].equals(X.loc[10:])  # recorded values and every other column stay
    moved = int(((median < low) | (median > high)).sum())  # where the median breaks the relation
    assert 0 < moved < 10 and clamp.learned_ == {
        "clamp median": median,
        "filled": 10,
        "held at a bound": moved,
    }
    with pytest.raises(KeyError):  # a bound that is missing fails, never a silent skip
        bench.Clamp(MONEY).fit(X).transform(X.drop(columns="spend_180d"))


def test_a_candidate_clamps_before_its_selection_can_drop_the_bounds(purchases):
    X = purchases
    recipe = bench.Recipe(skew=1, blank="mode", scaler="standard")
    step = clone(bench.candidate(bench.Clamp(MONEY), ["spend_365d", "level"], recipe))
    assert [name for name, _ in step.steps] == ["clamp", "select", "recipe"]
    chosen = step[:2].fit_transform(X)  # after the clamp and the selection, before the recipe
    assert list(chosen.columns) == ["spend_365d", "level"] and chosen["spend_365d"].notna().all()
    assert step.fit(X).transform(X).shape == (len(X), 3 + 1)  # three levels, one number


def test_every_setting_is_an_argument():
    for make in (bench.Clamp, bench.Recipe, bench.candidate):  # no hidden defaults
        with pytest.raises(TypeError):
            make()
    with pytest.raises(TypeError):  # the selection's size alone has a default, set by the grid
        bench.Selection(Coded(), NOISE)


def test_a_tree_s_recipe_neither_logs_nor_scales(purchases):
    X = purchases.drop(columns="level")
    recipe = bench.Recipe(skew=np.inf, blank="mode", scaler="none").fit(X)
    assert recipe.logged_ == [] and recipe.sources_ == list(X.columns)
    assert np.allclose(recipe.transform(X), X.fillna(X.median()))  # the median, nothing else


class Coded(TransformerMixin, BaseEstimator):
    """A small recipe: the dummies of the category column "group", then the scaled numbers, each
    output column named by its source column, as the notebook's recipe names them."""

    def fit(self, X, y=None):
        self.levels_ = sorted(X["group"].unique()) if "group" in X else []
        self.numbers_ = [column for column in X if column != "group"]
        self.scaler_ = StandardScaler().fit(X[self.numbers_])
        self.sources_ = ["group"] * len(self.levels_) + self.numbers_
        return self

    def transform(self, X):
        dummies = [(X["group"] == level).to_numpy(dtype=float) for level in self.levels_]
        return np.column_stack([*dummies, self.scaler_.transform(X[self.numbers_])])


NOISE = ["noise", "shadow"]


@pytest.fixture(scope="module")
def mixed(data):
    """The rows with a noisy twin of x1, a category column read from x2, and two noise columns."""
    X, y, splits, inner = data
    draws = np.random.default_rng(2)
    group = np.select([X["x2"] > 0.5, X["x2"] < -0.5], ["high", "low"], "middle")
    extra = {"twin": X["x1"] + draws.normal(scale=0.25, size=ROWS), "group": group}
    extra |= {"noise": draws.normal(size=ROWS), "shadow": draws.permutation(X["x1"].to_numpy())}
    return X.assign(**extra), y, splits, inner


def test_table_by_hand():
    def result(f1):
        return pd.DataFrame(
            {
                "cutoff": [0.5, 0.5],
                "F1": f1,
                "always-1 F1": [0.6, 0.6],
                "ROC AUC": [0.7, 0.8],
                "labels": [np.array([1, 0]), np.array([1, 1])],
                "probabilities": [np.array([0.9, 0.2]), np.array([0.8, 0.4])],
            }
        )

    folds = FOLDS[:2]
    rows = bench.table({"a": result([0.70, 0.66]), "b": result([0.64, 0.65])}, folds, "a")
    names = ["mean F1", "baseline F1", "gain", "folds won", "p", "ROC AUC", "predicted 1"]
    assert list(rows.columns) == names
    assert rows.loc["b", "gain"] == pytest.approx(-0.035) and rows.loc["b", "folds won"] == 0
    assert np.isnan(rows.loc["a", "p"])  # the reference against itself: no spread, no test
    against_baseline = bench.table({"b": result([0.64, 0.65])}, folds)
    assert against_baseline.loc["b", "gain"] == pytest.approx(0.045)
    assert against_baseline.loc["b", "baseline F1"] == pytest.approx(0.6)
    assert against_baseline.loc["b", "predicted 1"] == pytest.approx(0.5)  # 1 of 2, 1 of 2


def test_redundant_drops_the_twin_with_less_information(mixed):
    X, y, _, _ = mixed
    assert bench.redundant(X, y, 0.95, random_state=0) == {"twin"}
    assert bench.redundant(X.drop(columns="twin"), y, 0.95, random_state=0) == set()


def test_importance_by_hand(mixed):
    X, y, _, _ = mixed
    columns = ["x1", "x2", "group", "noise"]
    model = bench.PreparedEstimator(Coded(), LogisticRegression()).fit(X[columns], y)
    scaled = model.estimator_.coef_[0] * model.preprocessor_.transform(X[columns]).std(axis=0)
    weight = bench.importance(model, X[columns])
    assert weight["group"] == pytest.approx(np.sqrt(np.mean(scaled[:3] ** 2)))  # three dummies
    assert weight["x1"] == pytest.approx(abs(scaled[3]))
    assert weight.index[0] == "x1" and weight.is_monotonic_decreasing


def test_the_selection_keeps_what_outweighs_both_noise_columns(mixed):
    X, y, _, _ = mixed
    chosen = bench.Selection(Coded(), NOISE, limit=0.95, random_state=0).fit(X, y)
    assert chosen.dropped_ == {"twin"}
    floor = chosen.weight_[NOISE].max()
    assert all(chosen.weight_[column] > floor for column in chosen.kept_)
    assert {"x1", "x2"} <= set(chosen.kept_) and not set(NOISE) & set(chosen.kept_)
    top = bench.Selection(Coded(), NOISE, limit=0.95, random_state=0, size=1).fit(X, y)
    assert top.kept_ == ["x1"] and list(top.transform(X).columns) == ["x1"]
    assert set(top.fate_.index) == set(X.columns) and top.fate_["twin"] == "redundant"
    assert top.fate_["x1"] == "kept" and top.fate_["x2"] == "below the size cut"
    assert (top.fate_[NOISE] == "below the noise").all()


def test_a_selection_in_the_benchmark_reads_no_label_after_the_fold(mixed):
    X, y, splits, inner = mixed
    later = np.arange(ROWS) > splits[0][0].max()
    driven = y.where(~later, (X["unread"] > 0).astype(int))  # later labels follow an unread column
    select = bench.Selection(Coded(), NOISE, limit=0.95, random_state=0)
    step, grid = Pipeline([("select", select), ("recipe", Coded())]), {SIZE: [1, None]}
    before, after = (
        bench.benchmark(step, LogisticRegression(), X.columns, X, labels, splits, inner, grid=grid)
        for labels in (y, driven)
    )
    for name in (SIZE, "cutoff"):
        assert after.loc[1, name] == before.loc[1, name]
    assert np.array_equal(after.loc[1, "probabilities"], before.loc[1, "probabilities"])
