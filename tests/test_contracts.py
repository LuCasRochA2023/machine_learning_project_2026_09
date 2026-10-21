"""Contract tests C1-C18 (docs/DESIGN.md): one assertion per test, names carry the contract id.

``project.config`` is required at module level; every other module is imported through
``pytest.importorskip`` inside a fixture. Fixtures read ``data/sample/`` only.

The schemas check dtype *kind* (numeric vs text) through ``pa.Check`` instead of exact dtypes,
because pandera's mapping of pandas 3 ``str`` columns may vary; train count columns are float64
(65 all-null rows) while the same columns are int64 in test.
"""

from __future__ import annotations

import importlib.util
import inspect
import re
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pandas as pd
import pandera.pandas as pa
import pytest
from sklearn.base import clone
from sklearn.compose import ColumnTransformer

cfg = pytest.importorskip("project.config")

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "data" / "sample"
SRC = ROOT / "src" / "project"
IDEA = ROOT / "handin.yml"
DELIVERABLES = ROOT / "deliverables"
SHARE = DELIVERABLES / "share"
SAMPLE_BYTES_CAP = 1_048_576  # docs/DESIGN.md 3b sample table

TARGET = "repeat_purchase_90d"
ROW_KEY = "ID"
GROUP = "customer_id"
DATE = "purchase_date"
IDENTIFIERS = {ROW_KEY, GROUP, DATE, "random_noise", "document_series"}  # contract C5
SUBMISSION_COLUMNS = [ROW_KEY, TARGET]  # contract C13 (docs/DESIGN.md)
CLIENTES_ADMITTED = {"country_or_region", "commercial_region", "island"}  # design note 3b
DERIVED = {"month", "weekday"}  # design note 3b (docs/DESIGN.md), purchase_date row
NUM_STEPS = ["impute", "log1p", "scale"]  # contract C9 (carried unchanged, docs/DESIGN.md)
IMPUTE_SUBSTEPS = ["median", "first_buyer", "clamp"]  # docs/DESIGN.md order inside the impute step
INDICATOR = "missingindicator_"
CONTROLS = ["random_noise", "shadow"]
RULE1_COLUMNS = ["prior_mean_purchase_value", "prior_max_purchase_value"]  # contract C2, R3 rule 1
WINDOW = ("spend_180d", "spend_365d", "prior_total_spend")  # contract C4 rule 2, C4b
FIRST_BUYER_COLUMNS = [  # docs/DESIGN.md, C4c
    "prior_std_gap_days",
    "prior_mean_gap_days",
    "prior_std_purchase_value",
    "prior_mean_purchase_value",
    "days_since_previous_purchase",
    "prior_min_purchase_value",
    "prior_max_purchase_value",
]
OOF_TABLE = ["fold", "train rows", "inner folds", "tau", "features kept", "predicted positive"]
DESIGN_HEADINGS = ["3a validation split", "3b cleaning rules", "3c model and feature selection"]
BUILD_VOCABULARY: list[str] = []

# train.csv schema (README data dictionary); test = train minus target.
NUMERIC_PREDICTORS = [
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
]
TEXT_PREDICTORS = [
    "payment_type",
    "salesperson",
    "commercial_zone",
    "transport_method",
    "warehouse",
    "document_series",
    DATE,
]
# clientes.csv schema (README data dictionary)
CLIENTES_COLUMNS = [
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
]


# --- schemas (contract C1) -----------------------------------------------------------------------
def _is_numeric(s: pd.Series) -> bool:
    return bool(pd.api.types.is_numeric_dtype(s))


def _is_text(s: pd.Series) -> bool:
    return not pd.api.types.is_numeric_dtype(s)


def _numeric(nullable: bool = True) -> pa.Column:
    return pa.Column(checks=pa.Check(_is_numeric, name="numeric_kind"), nullable=nullable)


def _text() -> pa.Column:
    return pa.Column(checks=pa.Check(_is_text, name="text_kind"), nullable=True)


def _transaction_columns(with_target: bool) -> dict[str, pa.Column]:
    cols: dict[str, pa.Column] = {c: _numeric() for c in NUMERIC_PREDICTORS}
    cols.update({c: _text() for c in TEXT_PREDICTORS})
    cols[GROUP] = pa.Column(int, nullable=False)
    cols[ROW_KEY] = pa.Column(int, unique=True, nullable=False)
    cols["random_noise"] = _numeric()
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


# --- helpers -----------------------------------------------------------------------------------
def _load_script(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _idea_value(key: str) -> str:
    for line in IDEA.read_text(encoding="utf-8").splitlines():
        m = re.match(rf"^{key}:\s*(.+?)\s*$", line.strip())
        if m:
            return m.group(1)
    raise KeyError(key)


def _kaggle_rows() -> int:
    m = re.search(r"kaggle_csv:(\d+)", _idea_value("deliverables"))
    assert m is not None, "handin.yml deliverables has no kaggle_csv:<rows>"
    return int(m.group(1))


def _pdf_cap() -> int:
    m = re.search(r"pdf:(\d+)", _idea_value("deliverables"))
    assert m is not None, "handin.yml deliverables has no pdf:<pages>"
    return int(m.group(1))


def _dense(z: object) -> np.ndarray:
    return z.toarray() if hasattr(z, "toarray") else np.asarray(z)


def _rule1_rows(frame: pd.DataFrame, col: str, tol: float) -> pd.Series:
    """Rows where ``col`` exceeds ``prior_total_spend × tol`` with a positive prior count."""
    return (frame["prior_purchase_count"] > 0) & (frame[col] > frame["prior_total_spend"] * tol)


def _positions(raw_mask: pd.Series, clean_frame: pd.DataFrame) -> np.ndarray:
    """Positional rows of ``clean_frame`` (same order as the matrix, C7) hit by a raw-frame mask."""
    return np.flatnonzero(raw_mask.reindex(clean_frame.index).fillna(False).to_numpy())


def _num_branch(pipe: object) -> tuple[object, list[str]]:
    """The fitted ``num`` branch of the C9 preprocess and its input columns."""
    for name, trans, cols in pipe.named_steps["preprocess"].transformers_:
        if name == "num":
            return trans, list(cols)
    raise AssertionError("C9: the preprocess has no `num` branch")


def _impute_stage(pipe: object, frame: pd.DataFrame, upto: str) -> pd.DataFrame:
    """Output of the num branch's ``impute`` step through sub-step ``upto``, named columns."""
    num, cols = _num_branch(pipe)
    impute = num.named_steps["impute"]
    names = [n for n, _ in impute.steps]
    stage = impute[: names.index(upto) + 1]
    out = _dense(stage.transform(frame[cols]))
    return pd.DataFrame(out, columns=list(stage.get_feature_names_out(cols)), index=frame.index)


def _window_violations(stage: pd.DataFrame) -> int:
    lo, mid, hi = (stage[c] for c in WINDOW)
    return int(((mid < lo) | (mid > hi)).sum())


def _oof_table(text: str) -> tuple[list[str], list[str]]:
    """Header cells and body lines of the ``## Primary folds`` table in ``oof.md``."""
    lines = text.splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith("| fold |"))
    header = [c.strip() for c in lines[start].strip().strip("|").split("|")]
    body = []
    for line in lines[start + 2 :]:
        if not line.startswith("|"):
            break
        body.append(line)
    return header, body


def _synthetic_dates() -> pd.Series:
    """600 unique daily dates: the first 100 carry one row each (block 0 < 150 rows), the rest 3."""
    first = pd.date_range("2020-01-01", periods=100, freq="D").to_numpy()
    rest = pd.date_range("2020-04-10", periods=500, freq="D").repeat(3).to_numpy()
    return pd.Series(np.concatenate([first, rest]))


def _share_files() -> list[Path]:
    return sorted(p for p in SHARE.rglob("*") if p.is_file())


# --- fixtures (lazy importorskip per module) ---------------------------------------------------
@pytest.fixture(scope="module")
def settings() -> object:
    return cfg.Settings()


@pytest.fixture(scope="module")
def data_mod() -> ModuleType:
    return pytest.importorskip("project.data")


@pytest.fixture(scope="module")
def feat_mod() -> ModuleType:
    return pytest.importorskip("project.features")


@pytest.fixture(scope="module")
def split_mod() -> ModuleType:
    return pytest.importorskip("project.split")


@pytest.fixture(scope="module")
def model_mod() -> ModuleType:
    return pytest.importorskip("project.model")


@pytest.fixture(scope="module")
def select_mod() -> ModuleType:
    return pytest.importorskip("project.select")


@pytest.fixture(scope="module")
def predict_mod() -> ModuleType:
    return pytest.importorskip("project.predict")


@pytest.fixture(scope="module")
def pipeline_mod() -> ModuleType:
    return pytest.importorskip("project.pipeline")


@pytest.fixture(scope="module")
def algo_mod() -> ModuleType:
    return pytest.importorskip("project.algorithms")


@pytest.fixture(scope="module")
def raw(data_mod: ModuleType) -> object:
    return data_mod.load_raw(SAMPLE)


@pytest.fixture(scope="module")
def clean_train(data_mod: ModuleType, raw: object, settings: object) -> pd.DataFrame:
    return data_mod.clean(raw.train, settings)


@pytest.fixture(scope="module")
def clean_test(data_mod: ModuleType, raw: object, settings: object) -> pd.DataFrame:
    return data_mod.clean(raw.test, settings)


@pytest.fixture(scope="module")
def engineered(
    feat_mod: ModuleType, clean_train: pd.DataFrame, raw: object, settings: object
) -> pd.DataFrame:
    return feat_mod.engineer(clean_train, raw.clientes, settings)


@pytest.fixture(scope="module")
def engineered_test(
    feat_mod: ModuleType, clean_test: pd.DataFrame, raw: object, settings: object
) -> pd.DataFrame:
    return feat_mod.engineer(clean_test, raw.clientes, settings)


@pytest.fixture(scope="module")
def matrix(
    feat_mod: ModuleType, engineered: pd.DataFrame, settings: object
) -> tuple[pd.DataFrame, pd.Series]:
    x, y = feat_mod.build_matrix(engineered, settings)
    return x, y


@pytest.fixture(scope="module")
def matrix_test(
    feat_mod: ModuleType, engineered_test: pd.DataFrame, settings: object
) -> pd.DataFrame:
    x, _ = feat_mod.build_matrix(engineered_test, settings)
    return x


@pytest.fixture(scope="module")
def dates(engineered: pd.DataFrame) -> pd.Series:
    return engineered[DATE].reset_index(drop=True)


@pytest.fixture(scope="module")
def customers(engineered: pd.DataFrame) -> pd.Series:
    return engineered[GROUP].reset_index(drop=True)


@pytest.fixture(scope="module")
def time_splitter(split_mod: ModuleType, settings: object) -> object:
    return split_mod.primary_splitter(settings)


@pytest.fixture(scope="module")
def folds(
    matrix: tuple[pd.DataFrame, pd.Series], time_splitter: object, dates: pd.Series
) -> list[tuple[np.ndarray, np.ndarray]]:
    x, y = matrix
    return list(time_splitter.split(x, y, groups=dates))


@pytest.fixture(scope="module")
def fitted_pipeline(
    model_mod: ModuleType, matrix: tuple[pd.DataFrame, pd.Series], settings: object
) -> object:
    x, y = matrix
    return model_mod.make_pipeline(x, settings).fit(x, y)


@pytest.fixture(scope="module")
def fold_pipeline(
    model_mod: ModuleType,
    matrix: tuple[pd.DataFrame, pd.Series],
    folds: list[tuple[np.ndarray, np.ndarray]],
    settings: object,
) -> object:
    """C9 pipeline fitted on the first validated fold's train rows only."""
    x, y = matrix
    tr, _ = folds[0]
    return model_mod.make_pipeline(x.iloc[tr], settings).fit(x.iloc[tr], y.iloc[tr])


@pytest.fixture(scope="module")
def oof(
    model_mod: ModuleType,
    matrix: tuple[pd.DataFrame, pd.Series],
    time_splitter: object,
    dates: pd.Series,
    settings: object,
) -> object:
    x, y = matrix
    return model_mod.oof_predict(x, y, time_splitter, dates, dates, settings)


@pytest.fixture(scope="module")
def selection_run(
    select_mod: ModuleType,
    split_mod: ModuleType,
    feat_mod: ModuleType,
    engineered: pd.DataFrame,
    time_splitter: object,
    dates: pd.Series,
    settings: object,
) -> list[SimpleNamespace]:
    """One ``select_with_importance`` call per outer fold-train, two spies reset per fold.

    Records the row count of every ``ColumnTransformer`` fit (C10 leak check) and the keyword
    arguments of every ``mutual_info_classif`` call (C16 mask check). docs/DESIGN.md demands the
    inequalities "in every fold", so the C10/C16 tests iterate these records.
    """
    x, y = feat_mod.build_matrix(engineered, settings, controls=True)
    return [
        _selection_record(select_mod, split_mod, (x, y, dates), tr, settings)
        for tr, _ in time_splitter.split(x, y, groups=dates)
    ]


def _selection_record(
    select_mod: ModuleType,
    split_mod: ModuleType,
    data: tuple[pd.DataFrame, pd.Series, pd.Series],
    tr: np.ndarray,
    settings: object,
) -> SimpleNamespace:
    """Run the selector on the rows ``tr`` with fresh spies and return what they saw."""
    x, y, dates = data
    xtr, ytr, dtr = x.iloc[tr], y.iloc[tr], dates.iloc[tr]
    inner = split_mod.inner_time_splitter(settings)
    inner_sizes = [len(itr) for itr, _ in inner.split(xtr, ytr, groups=dtr)]
    fit_sizes: list[int] = []
    mi_calls: list[tuple[tuple, dict]] = []
    with pytest.MonkeyPatch.context() as mp:
        orig_fit, orig_ft = ColumnTransformer.fit, ColumnTransformer.fit_transform
        orig_mi = select_mod.mutual_info_classif

        def spy_fit(self: ColumnTransformer, X: object, y: object = None, **kw: object) -> object:  # noqa: N803
            fit_sizes.append(len(X))
            return orig_fit(self, X, y, **kw)

        def spy_ft(self: ColumnTransformer, X: object, y: object = None, **kw: object) -> object:  # noqa: N803
            fit_sizes.append(len(X))
            return orig_ft(self, X, y, **kw)

        def spy_mi(*args: object, **kw: object) -> object:
            mi_calls.append((args, kw))
            return orig_mi(*args, **kw)

        mp.setattr(ColumnTransformer, "fit", spy_fit)
        mp.setattr(ColumnTransformer, "fit_transform", spy_ft)
        mp.setattr(select_mod, "mutual_info_classif", spy_mi)
        kept, imp = select_mod.select_with_importance(xtr, ytr, dtr, settings)
    return SimpleNamespace(
        kept=kept,
        imp=imp,
        fit_sizes=fit_sizes,
        inner_sizes=inner_sizes,
        n_train=len(tr),
        mi_calls=mi_calls,
        xtr=xtr,
        ytr=ytr,
    )


@pytest.fixture(scope="module")
def oof_report(
    pipeline_mod: ModuleType, settings: object, tmp_path_factory: pytest.TempPathFactory
) -> SimpleNamespace:
    """``oof.md`` written from one primary OOF run on the sample (C8b table and measured line)."""
    prep = pipeline_mod.prepare(SAMPLE, settings)
    res = pipeline_mod.run_oof(prep, settings, with_secondary=False)
    out = tmp_path_factory.mktemp("oof") / "oof.md"
    pipeline_mod.write_oof_report(res, pipeline_mod.threshold_lines(res, settings), out)
    return SimpleNamespace(res=res, text=out.read_text(encoding="utf-8"))


# --- C14 config ---------------------------------------------------------------------------------
def test_c14_settings_without_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    assert isinstance(cfg.Settings().seed, int), "C14: Settings() must work with no .env"


def test_c14_no_literal_random_state() -> None:
    pattern = re.compile(r"random_state\s*=\s*\d")
    hits = [p.name for p in SRC.glob("*.py") if pattern.search(p.read_text(encoding="utf-8"))]
    assert hits == [], f"C14: literal random_state in {hits}; use settings.seed"


# --- C1 schemas and sample ---------------------------------------------------------------------
def test_c1_sample_under_1mb(data_mod: ModuleType) -> None:
    total = sum(p.stat().st_size for p in SAMPLE.glob("*.csv"))
    assert total <= SAMPLE_BYTES_CAP, f"C1: data/sample is {total} B"


def test_c1_train_schema(raw: object) -> None:
    TRAIN_SCHEMA.validate(raw.train, lazy=True)
    assert raw.train.shape[1] == 39, "C1: train has the 39 profiled columns (docs/DESIGN.md)"


def test_c1_test_schema(raw: object) -> None:
    TEST_SCHEMA.validate(raw.test, lazy=True)
    assert set(raw.test.columns) == set(raw.train.columns) - {TARGET}, "C1: test ≠ train − target"


def test_c1_submission_schema(raw: object) -> None:
    SUBMISSION_SCHEMA.validate(raw.sample_submission, lazy=True)
    assert raw.sample_submission[ROW_KEY].is_unique, "C1: sample_submission ID unique"


def test_c1_clientes_schema(raw: object) -> None:
    CLIENTES_SCHEMA.validate(raw.clientes, lazy=True)
    assert raw.clientes[GROUP].is_unique, "C1: clientes customer_id unique"


# --- C2 sentinels and R3 rule 1 ----------------------------------------------------------------
def test_c2_sample_holds_sentinels(raw: object, settings: object) -> None:
    present = (raw.train[list(settings.sentinel_columns)].max() >= 1e8).all()
    assert present, "C2: data/sample must hold ≥ 1 sentinel row per column"


def test_c2_no_sentinel_after_clean_train(clean_train: pd.DataFrame, settings: object) -> None:
    peak = clean_train[NUMERIC_PREDICTORS].abs().max()
    assert (peak < settings.sentinel_cap).all(), f"C2: value ≥ cap after clean in {peak.idxmax()}"


def test_c2_no_sentinel_after_clean_test(clean_test: pd.DataFrame, settings: object) -> None:
    peak = clean_test[NUMERIC_PREDICTORS].abs().max()
    assert (peak < settings.sentinel_cap).all(), f"C2: value ≥ cap after clean in {peak.idxmax()}"


def test_c2_sample_holds_rule1_rows_train(raw: object, settings: object) -> None:
    tol = settings.consistency_tolerance
    counts = {c: int(_rule1_rows(raw.train, c, tol).sum()) for c in RULE1_COLUMNS}
    assert all(n >= 1 for n in counts.values()), f"C2: sample train lacks rule-1 rows {counts}"


def test_c2_sample_holds_rule1_rows_test(raw: object, settings: object) -> None:
    tol = settings.consistency_tolerance
    counts = {c: int(_rule1_rows(raw.test, c, tol).sum()) for c in RULE1_COLUMNS}
    assert all(n >= 1 for n in counts.values()), f"C2: sample test lacks rule-1 rows {counts}"


def test_c2_rule1_bound_after_clean_train(clean_train: pd.DataFrame, settings: object) -> None:
    repeat = clean_train[clean_train["prior_purchase_count"] > 0]
    cap = repeat["prior_total_spend"] * settings.consistency_tolerance
    bad = [c for c in RULE1_COLUMNS if not ((repeat[c] <= cap) | repeat[c].isna()).all()]
    assert bad == [], f"C2 rule 1: {bad} exceed prior_total_spend × tol after clean (train)"


def test_c2_rule1_bound_after_clean_test(clean_test: pd.DataFrame, settings: object) -> None:
    repeat = clean_test[clean_test["prior_purchase_count"] > 0]
    cap = repeat["prior_total_spend"] * settings.consistency_tolerance
    bad = [c for c in RULE1_COLUMNS if not ((repeat[c] <= cap) | repeat[c].isna()).all()]
    assert bad == [], f"C2 rule 1: {bad} exceed prior_total_spend × tol after clean (test)"


def test_c2_rule1_rows_carry_indicator(
    raw: object,
    clean_train: pd.DataFrame,
    matrix: tuple[pd.DataFrame, pd.Series],
    fitted_pipeline: object,
    settings: object,
) -> None:
    x, _ = matrix
    bad = []
    for col in RULE1_COLUMNS:
        pos = _positions(_rule1_rows(raw.train, col, settings.consistency_tolerance), clean_train)
        stage = _impute_stage(fitted_pipeline, x.iloc[pos], "median")
        if not (stage[INDICATOR + col] == 1).all():
            bad.append(col)
    assert bad == [], f"C2 rule 1: missing indicator ≠ 1 on blanked rows of {bad}"


# --- C3 all-null rows ---------------------------------------------------------------------------
def test_c3_all_null_rows_dropped(raw: object, clean_train: pd.DataFrame) -> None:
    predictors = [c for c in raw.train.columns if c not in {ROW_KEY, GROUP, TARGET}]
    n_all_null = int(raw.train[predictors].isna().all(axis=1).sum())
    assert len(clean_train) == len(raw.train) - n_all_null, "C3: drop exactly the all-null rows"


def test_c3_no_all_null_row_remains(clean_train: pd.DataFrame) -> None:
    predictors = [c for c in clean_train.columns if c not in {ROW_KEY, GROUP, TARGET}]
    assert not clean_train[predictors].isna().all(axis=1).any(), "C3: all-null row after clean"


def test_c3_purchase_count_365d_no_null(clean_train: pd.DataFrame) -> None:
    n = int(clean_train["purchase_count_365d"].isna().sum())
    assert n == 0, f"C3: {n} null purchase_count_365d after clean (DESIGN.md anchor for rule 2)"


# --- C4 bounds and R3 rule 2 -------------------------------------------------------------------
def test_c4_bounds_hold(clean_train: pd.DataFrame, settings: object) -> None:
    bad = [c for c in settings.nonneg_columns if (clean_train[c].dropna() < 0).any()]
    assert bad == [], f"C4: negative values survive clean in {bad}"


def test_c4_clean_does_not_mutate_input(
    data_mod: ModuleType, raw: object, settings: object
) -> None:
    before = raw.train.copy(deep=True)
    data_mod.clean(raw.train, settings)
    pd.testing.assert_frame_equal(raw.train, before)


def test_c4_zero_window_spend_train(clean_train: pd.DataFrame) -> None:
    zero = clean_train.loc[clean_train["purchase_count_365d"] == 0, "spend_365d"]
    assert (zero == 0).all(), "C4 rule 2a: purchase_count_365d == 0 but spend_365d ≠ 0 (train)"


def test_c4_zero_window_spend_test(clean_test: pd.DataFrame) -> None:
    zero = clean_test.loc[clean_test["purchase_count_365d"] == 0, "spend_365d"]
    assert (zero == 0).all(), "C4 rule 2a: purchase_count_365d == 0 but spend_365d ≠ 0 (test)"


def test_c4_window_bound_after_clean_train(clean_train: pd.DataFrame, settings: object) -> None:
    s = clean_train["spend_365d"]
    cap = clean_train["prior_total_spend"] * settings.consistency_tolerance
    inside = (s >= clean_train["spend_180d"]) & (s <= cap)
    assert (inside | s.isna()).all(), "C4 rule 2b: spend_365d outside [spend_180d, total × tol]"


def test_c4_window_bound_after_clean_test(clean_test: pd.DataFrame, settings: object) -> None:
    s = clean_test["spend_365d"]
    cap = clean_test["prior_total_spend"] * settings.consistency_tolerance
    inside = (s >= clean_test["spend_180d"]) & (s <= cap)
    assert (inside | s.isna()).all(), "C4 rule 2b: spend_365d outside [spend_180d, total × tol]"


def test_c4_masked_spend_stays_nan(raw: object, clean_train: pd.DataFrame) -> None:
    masked = raw.train["spend_365d"].isna() & (raw.train["purchase_count_365d"] > 0)
    still = clean_train.loc[clean_train.index.intersection(raw.train.index[masked]), "spend_365d"]
    assert len(still) > 0 and still.isna().all(), "C4 rule 2c: masked spend_365d filled in clean"


def test_c4_bounds_hold_test(clean_test: pd.DataFrame, settings: object) -> None:
    bad = [c for c in settings.nonneg_columns if (clean_test[c].dropna() < 0).any()]
    assert bad == [], f"C4 (test file, docs/DESIGN.md): negative values survive clean in {bad}"


def test_c4_masked_spend_stays_nan_test(raw: object, clean_test: pd.DataFrame) -> None:
    masked = raw.test["spend_365d"].isna() & (raw.test["purchase_count_365d"] > 0)
    still = clean_test.loc[clean_test.index.intersection(raw.test.index[masked]), "spend_365d"]
    assert len(still) > 0 and still.isna().all(), "C4 rule 2c: masked spend_365d filled (test)"


# --- C4b clamp step and nested-window invariant ------------------------------------------------
def test_c4b_nested_window_fold_train(
    fold_pipeline: object,
    matrix: tuple[pd.DataFrame, pd.Series],
    folds: list[tuple[np.ndarray, np.ndarray]],
) -> None:
    x, _ = matrix
    n = _window_violations(_impute_stage(fold_pipeline, x.iloc[folds[0][0]], "clamp"))
    assert n == 0, f"C4b: {n} fold-train rows violate spend_180d ≤ spend_365d ≤ prior_total_spend"


def test_c4b_nested_window_validation(
    fold_pipeline: object,
    matrix: tuple[pd.DataFrame, pd.Series],
    folds: list[tuple[np.ndarray, np.ndarray]],
) -> None:
    x, _ = matrix
    n = _window_violations(_impute_stage(fold_pipeline, x.iloc[folds[0][1]], "clamp"))
    assert n == 0, f"C4b: {n} validation rows violate the nested-window invariant"


def test_c4b_nested_window_test(fold_pipeline: object, matrix_test: pd.DataFrame) -> None:
    n = _window_violations(_impute_stage(fold_pipeline, matrix_test, "clamp"))
    assert n == 0, f"C4b: {n} clean(test) rows violate the nested-window invariant"


def test_c4b_clamp_is_stateless(
    fold_pipeline: object,
    matrix: tuple[pd.DataFrame, pd.Series],
    folds: list[tuple[np.ndarray, np.ndarray]],
) -> None:
    x, _ = matrix
    tr, va = folds[0]
    a = _impute_stage(fold_pipeline, x.iloc[tr], "first_buyer").to_numpy()
    b = _impute_stage(fold_pipeline, x.iloc[va], "first_buyer").to_numpy()
    clamp = _num_branch(fold_pipeline)[0].named_steps["impute"].named_steps["clamp"]
    fit_a = _dense(clone(clamp).fit(a).transform(b))
    fit_b = _dense(clone(clamp).fit(b).transform(b))
    assert np.array_equal(fit_a, fit_b, equal_nan=True), "C4b: clamp output depends on fit rows"


# --- C4c first-buyer imputation ----------------------------------------------------------------
def test_c4c_first_buyer_zero(
    fitted_pipeline: object, matrix: tuple[pd.DataFrame, pd.Series]
) -> None:
    x, _ = matrix
    first = x[x["prior_purchase_count"] == 0]
    stage = _impute_stage(fitted_pipeline, first, "first_buyer")
    assert len(first) > 0 and (stage[FIRST_BUYER_COLUMNS] == 0).all().all(), "C4c: ≠ 0"


def test_c4c_first_buyer_indicator(
    fitted_pipeline: object, matrix: tuple[pd.DataFrame, pd.Series]
) -> None:
    x, _ = matrix
    # The all-null filter mirrors the sample (0 of 142 first buyers have a non-null column)
    first = x[(x["prior_purchase_count"] == 0) & x[FIRST_BUYER_COLUMNS].isna().all(axis=1)]
    stage = _impute_stage(fitted_pipeline, first, "first_buyer")
    flags = stage[[INDICATOR + c for c in FIRST_BUYER_COLUMNS]]
    assert len(first) > 0 and (flags == 1).all().all(), "C4c: first-buyer indicator ≠ 1"


def test_c4c_repeat_buyer_median(
    fitted_pipeline: object, matrix: tuple[pd.DataFrame, pd.Series]
) -> None:
    x, _ = matrix
    repeat = x["prior_purchase_count"] > 0
    stage = _impute_stage(fitted_pipeline, x, "first_buyer")
    bad = []
    for col in FIRST_BUYER_COLUMNS:
        rows = repeat & x[col].isna()
        expected = float(x.loc[repeat, col].median())  # median of the non-null fold-train values
        if rows.any() and not np.allclose(stage.loc[rows, col], expected):
            bad.append(col)
    assert bad == [], f"C4c: repeat-buyer NaN not filled with the non-null fold-train median: {bad}"


# --- C5 identifiers out -------------------------------------------------------------------------
def test_c5_identifiers_absent(matrix: tuple[pd.DataFrame, pd.Series]) -> None:
    x, _ = matrix
    assert IDENTIFIERS.isdisjoint(x.columns), f"C5: {IDENTIFIERS & set(x.columns)} in matrix"


def test_c5_target_absent(matrix: tuple[pd.DataFrame, pd.Series]) -> None:
    x, _ = matrix
    assert TARGET not in x.columns, "C5: target leaked into the model matrix"


# --- C6 causality -------------------------------------------------------------------------------
def test_c6_causal_truncation(
    feat_mod: ModuleType, clean_train: pd.DataFrame, raw: object, settings: object
) -> None:
    cutoff = clean_train[DATE].median()
    mask = clean_train[DATE] <= cutoff
    truncated = feat_mod.engineer(clean_train[mask], raw.clientes, settings)
    full = feat_mod.engineer(clean_train, raw.clientes, settings).loc[mask]
    pd.testing.assert_frame_equal(truncated, full)


# --- C7 join ------------------------------------------------------------------------------------
def test_c7_row_count_preserved(clean_train: pd.DataFrame, engineered: pd.DataFrame) -> None:
    assert len(engineered) == len(clean_train), "C7: join changed the row count"


def test_c7_id_order_preserved(clean_train: pd.DataFrame, engineered: pd.DataFrame) -> None:
    assert engineered[ROW_KEY].tolist() == clean_train[ROW_KEY].tolist(), "C7: ID order changed"


def test_c7_only_admitted_columns_added(
    clean_train: pd.DataFrame, engineered: pd.DataFrame
) -> None:
    added = set(engineered.columns) - set(clean_train.columns)
    assert added <= DERIVED | CLIENTES_ADMITTED, f"C7: unapproved columns {added}"


# --- C8 split (replaced: date-aligned blocks, outer gate) --------------------------------------
def test_c8_date_blocks_partition_rows(
    split_mod: ModuleType, dates: pd.Series, settings: object
) -> None:
    blocks = split_mod.date_blocks(dates, settings.n_blocks)
    flat = np.sort(np.concatenate(blocks))
    assert np.array_equal(flat, np.arange(len(dates))), "C8: date_blocks is not a partition"


def test_c8_date_blocks_no_shared_date(
    split_mod: ModuleType, dates: pd.Series, settings: object
) -> None:
    sets = [set(dates.iloc[b]) for b in split_mod.date_blocks(dates, settings.n_blocks)]
    pairs = [(i, j) for i in range(len(sets)) for j in range(i + 1, len(sets))]
    shared = [p for p in pairs if sets[p[0]] & sets[p[1]]]
    assert shared == [], f"C8: a date sits in two blocks {shared}"


def test_c8_time_embargo(
    folds: list[tuple[np.ndarray, np.ndarray]], dates: pd.Series, settings: object
) -> None:
    gap = pd.Timedelta(days=settings.embargo_days)
    violations = [
        k
        for k, (tr, va) in enumerate(folds)
        if not dates.iloc[tr].max() + gap < dates.iloc[va].min()
    ]
    assert violations == [], f"C8: max(train) + {settings.embargo_days} d ≥ min(valid) in folds"


def test_c8_time_indices_disjoint(folds: list[tuple[np.ndarray, np.ndarray]]) -> None:
    overlap = [k for k, (tr, va) in enumerate(folds) if set(tr) & set(va)]
    assert overlap == [], f"C8: train/valid rows overlap in folds {overlap}"


def test_c8_fold_count_matches_get_n_splits(
    matrix: tuple[pd.DataFrame, pd.Series],
    time_splitter: object,
    folds: list[tuple[np.ndarray, np.ndarray]],
    dates: pd.Series,
) -> None:
    x, y = matrix
    assert len(folds) == time_splitter.get_n_splits(x, y, groups=dates), "C8: count mismatch"


def test_c8_outer_gate_train_rows(
    folds: list[tuple[np.ndarray, np.ndarray]], settings: object
) -> None:
    short = [k for k, (tr, _) in enumerate(folds) if len(tr) < settings.outer_min_train]
    assert short == [], f"C8: validated folds with < {settings.outer_min_train} train rows {short}"


def test_c8_outer_gate_inner_folds(
    split_mod: ModuleType,
    matrix: tuple[pd.DataFrame, pd.Series],
    folds: list[tuple[np.ndarray, np.ndarray]],
    dates: pd.Series,
    settings: object,
) -> None:
    x, y = matrix
    inner = split_mod.inner_time_splitter(settings)
    few = [
        k
        for k, (tr, _) in enumerate(folds)
        if inner.get_n_splits(x.iloc[tr], y.iloc[tr], groups=dates.iloc[tr])
        < settings.inner_min_folds
    ]
    assert few == [], f"C8: validated folds with < {settings.inner_min_folds} inner folds {few}"


def test_c8_synthetic_first_block_skipped(split_mod: ModuleType, settings: object) -> None:
    d = _synthetic_dates()
    x, y = pd.DataFrame({"v": np.arange(len(d))}), pd.Series(np.arange(len(d)) % 2)
    splitter = split_mod.primary_splitter(settings.model_copy(update={"embargo_days": 0}))
    n = len(list(splitter.split(x, y, groups=d)))
    assert n == settings.n_blocks - 2, f"C8: expected block 0 (100 rows) skipped, got {n} folds"


def test_c8_synthetic_get_n_splits_agrees(split_mod: ModuleType, settings: object) -> None:
    d = _synthetic_dates()
    x, y = pd.DataFrame({"v": np.arange(len(d))}), pd.Series(np.arange(len(d)) % 2)
    splitter = split_mod.primary_splitter(settings.model_copy(update={"embargo_days": 0}))
    n = len(list(splitter.split(x, y, groups=d)))
    assert splitter.get_n_splits(x, y, groups=d) == n, "C8: get_n_splits ≠ yielded on the fixture"


def test_c8_group_customers_disjoint(
    split_mod: ModuleType,
    matrix: tuple[pd.DataFrame, pd.Series],
    customers: pd.Series,
    settings: object,
) -> None:
    x, y = matrix
    gk = split_mod.make_group_splitter(settings)
    leaks = [
        k
        for k, (tr, va) in enumerate(gk.split(x, y, groups=customers))
        if set(customers.iloc[tr]) & set(customers.iloc[va])
    ]
    assert leaks == [], f"C8: customer on both sides in GroupKFold folds {leaks}"


# --- C8b no degenerate fold, oof.md table ------------------------------------------------------
def test_c8b_no_degenerate_fold(oof: object) -> None:
    shares = list(oof.pred_share)
    bad = [k + 1 for k, s in enumerate(shares) if not 0.0 < s < 1.0]
    assert shares and bad == [], f"C8b: folds predicting 100 % or 0 % positive {bad}"


def test_c8b_oof_table_columns(oof_report: SimpleNamespace) -> None:
    header, _ = _oof_table(oof_report.text)
    assert header == OOF_TABLE, f"C8b: oof.md table columns {header}"


def test_c8b_oof_table_one_row_per_fold(oof_report: SimpleNamespace) -> None:
    _, body = _oof_table(oof_report.text)
    assert len(body) == len(oof_report.res.primary.thresholds), "C8b: rows ≠ validated folds"


def test_c8b_block_rows_line(oof_report: SimpleNamespace) -> None:
    hits = re.findall(r"measured: block_rows = \[[\d, ]+\]", oof_report.text)
    assert len(hits) == 1, f"C8b: expected one `measured: block_rows = [...]` line, got {hits}"


# --- C9 pipeline (carried unchanged) -----------------------------------------------------------
def test_c9_estimator_last(
    model_mod: ModuleType, matrix: tuple[pd.DataFrame, pd.Series], settings: object
) -> None:
    pipe = model_mod.make_pipeline(matrix[0], settings)
    assert [n for n, _ in pipe.steps] == ["preprocess", "estimator"], "C9: step names/order"


def test_c9_numeric_branch_order(
    model_mod: ModuleType, matrix: tuple[pd.DataFrame, pd.Series], settings: object
) -> None:
    pipe = model_mod.make_pipeline(matrix[0], settings)
    branches = {n: t for n, t, _ in pipe.named_steps["preprocess"].transformers}
    assert [n for n, _ in branches["num"].steps] == NUM_STEPS, "C9: impute → log1p → scale"


def test_c9_impute_substep_order(
    model_mod: ModuleType, matrix: tuple[pd.DataFrame, pd.Series], settings: object
) -> None:
    pipe = model_mod.make_pipeline(matrix[0], settings)
    branches = {n: t for n, t, _ in pipe.named_steps["preprocess"].transformers}
    names = [n for n, _ in branches["num"].named_steps["impute"].steps]
    assert names == IMPUTE_SUBSTEPS, f"docs/DESIGN.md: impute sub-steps {names}"


def test_c9_unseen_level_no_nan(
    fitted_pipeline: object, matrix: tuple[pd.DataFrame, pd.Series]
) -> None:
    x, _ = matrix
    shifted = x.assign(payment_type="level_unseen_in_train")
    z = _dense(fitted_pipeline[:-1].transform(shifted))
    assert not np.isnan(z).any(), "C9: unseen payment_type level produced NaN"


def test_c9_unseen_level_same_width(
    fitted_pipeline: object, matrix: tuple[pd.DataFrame, pd.Series]
) -> None:
    x, _ = matrix
    shifted = x.assign(payment_type="level_unseen_in_train")
    width = _dense(fitted_pipeline[:-1].transform(x)).shape[1]
    assert _dense(fitted_pipeline[:-1].transform(shifted)).shape[1] == width, "C9: column count"


# --- C10 selection inside the folds (replaced) -------------------------------------------------
def test_c10_scorer_is_average_precision(select_mod: ModuleType) -> None:
    scoring = getattr(select_mod, "SELECTION_SCORING", None)
    assert scoring == "average_precision", f"C10: selection scorer is {scoring!r}"


def test_c10_preprocess_fits_inside_inner_folds(selection_run: list[SimpleNamespace]) -> None:
    for k, rec in enumerate(selection_run):
        n_inner_fits = sum(1 for s in rec.fit_sizes if s in rec.inner_sizes)
        assert n_inner_fits >= len(rec.inner_sizes), (
            f"C10 fold {k}: {n_inner_fits} preprocess fits on inner-train rows, expected "
            f"≥ {len(rec.inner_sizes)} (inner sizes {rec.inner_sizes}, fits seen {rec.fit_sizes})"
        )


def test_c10_preprocess_fit_sizes_allowed(selection_run: list[SimpleNamespace]) -> None:
    for k, rec in enumerate(selection_run):
        sizes = list(rec.fit_sizes)
        outside = sorted(set(sizes) - set(rec.inner_sizes) - {rec.n_train})
        assert outside == [], f"C10 fold {k}: preprocess fitted on row counts {outside}"
        full = sizes.count(rec.n_train)  # M2: filter + RFE share one fit on all fold-train
        assert full == 1, f"C10 fold {k}: {full} preprocess fits on all {rec.n_train} rows"


def test_c10_controls_never_retained(selection_run: list[SimpleNamespace]) -> None:
    for k, rec in enumerate(selection_run):
        floor = rec.imp.reindex(CONTROLS).max()  # NaN when no control reached the table
        below = [c for c in rec.kept if not pd.isna(floor) and not rec.imp[c] > floor]
        leaked = sorted(set(rec.kept) & set(CONTROLS))
        assert leaked == [] and below == [], (
            f"C10 fold {k}: controls {leaked}; at or below floor {below}"
        )


def test_c10_importance_one_entry_per_source(selection_run: list[SimpleNamespace]) -> None:
    for k, rec in enumerate(selection_run):
        ok = rec.imp.index.is_unique and set(rec.kept) <= set(rec.imp.index)
        assert ok, f"C10 fold {k}: importance index"


def test_c10_selection_onehot_unit_variance(
    select_mod: ModuleType, selection_run: list[SimpleNamespace], settings: object
) -> None:
    rec = selection_run[0]  # the transform is row-count independent; one fold-train suffices
    pre = select_mod.selection_preprocess(rec.xtr, settings)
    z = _dense(pre.fit_transform(rec.xtr, rec.ytr))
    cat = [i for i, n in enumerate(pre.get_feature_names_out()) if "cat__" in n]
    std = z[:, cat].std(axis=0)
    assert len(cat) > 0 and np.allclose(std[std > 0], 1.0, atol=1e-6), "C10: one-hot not scaled"


def test_c10_signature_fold_train_only(select_mod: ModuleType) -> None:
    names = set(inspect.signature(select_mod.select_features).parameters)
    assert names <= {"X_train", "y_train", "dates_train", "settings"}, f"C10: {names}"


# --- C11 metric (carried unchanged) ------------------------------------------------------------
def test_c11_f1_hand_value(model_mod: ModuleType) -> None:
    # TP = 3, FP = 1, FN = 2 → P = 0.75, R = 0.6 → F1 = 2·0.75·0.6 / 1.35 = 0.6667
    y = np.array([1, 1, 1, 1, 1, 0, 0, 0, 0, 0])
    y_hat = np.array([1, 1, 1, 0, 0, 1, 0, 0, 0, 0])
    assert model_mod.f1(y, y_hat) == pytest.approx(0.6667, abs=5e-5)


def test_c11_baseline_hand_value(model_mod: ModuleType) -> None:
    # p = 0.6 → 2p / (1 + p) = 1.2 / 1.6 = 0.75
    y = np.array([1, 1, 1, 1, 1, 1, 0, 0, 0, 0])
    assert model_mod.baseline_f1(y) == pytest.approx(0.75, abs=5e-5)


def test_c11_baseline_matches_config(model_mod: ModuleType, settings: object) -> None:
    # p = 0.5592 (full raw train, config.py L58) → 0.7173 (docs/DESIGN.md)
    y = np.r_[np.ones(5592, dtype=int), np.zeros(4408, dtype=int)]
    assert model_mod.baseline_f1(y) == pytest.approx(settings.baseline_f1, abs=5e-5)


def test_c11_oof_identical_across_seeded_runs(
    model_mod: ModuleType,
    matrix: tuple[pd.DataFrame, pd.Series],
    time_splitter: object,
    dates: pd.Series,
    settings: object,
    oof: object,
) -> None:
    x, y = matrix
    again = model_mod.oof_predict(x, y, time_splitter, dates, dates, settings)
    assert np.array_equal(oof.proba, again.proba, equal_nan=True), "C11: OOF not reproducible"


# --- C12 threshold (carried unchanged) ---------------------------------------------------------
def test_c12_threshold_per_fold_in_bounds(oof: object, settings: object) -> None:
    taus = list(oof.thresholds)
    inside = len(taus) == settings.n_blocks - 1 and all(0.0 < t < 1.0 for t in taus)
    assert inside, f"C12: per-fold τ missing or at a bound: {taus}"


def test_c12_signature_fold_train_only(model_mod: ModuleType) -> None:
    names = set(inspect.signature(model_mod.tune_threshold).parameters)
    forbidden = {n for n in names if re.search(r"val|test|hold", n)}
    assert forbidden == set(), f"C12: tune_threshold sees validation data via {forbidden}"


# --- C13 predict file (``make predict`` runs ``-k predict``) ------------------------------------
@pytest.fixture(scope="module")
def submission_path(
    predict_mod: ModuleType, settings: object, tmp_path_factory: pytest.TempPathFactory
) -> Path:
    out = tmp_path_factory.mktemp("predict")
    path = predict_mod.predict_submission(SAMPLE, out, settings)
    prefix = re.escape(_idea_value("submission_prefix"))
    assert re.fullmatch(rf"{prefix}\d{{2}}\.csv", path.name), f"C13: file name {path.name}"
    return path


@pytest.fixture(scope="module")
def submission(submission_path: Path) -> pd.DataFrame:
    return pd.read_csv(submission_path)


def test_c13_predict_columns(submission: pd.DataFrame) -> None:
    assert submission.columns.tolist() == SUBMISSION_COLUMNS, "C13: columns / index column"


def test_c13_predict_row_count(submission: pd.DataFrame) -> None:
    assert len(submission) == _kaggle_rows(), "C13: row count ≠ handin.yml kaggle_csv rows"


def test_c13_predict_ids_match_test(submission: pd.DataFrame, raw: object) -> None:
    assert set(submission[ROW_KEY]) == set(raw.test[ROW_KEY]), "C13: ID set ≠ test.csv"


def test_c13_predict_id_order(submission: pd.DataFrame, raw: object) -> None:
    assert submission[ROW_KEY].tolist() == raw.test[ROW_KEY].tolist(), "C13: ID order ≠ test.csv"


def test_c13_predict_ids_unique(submission: pd.DataFrame) -> None:
    assert submission[ROW_KEY].is_unique, "C13: duplicate ID"


def test_c13_predict_label_domain(submission: pd.DataFrame) -> None:
    assert submission[TARGET].isin([0, 1]).all(), "C13: value outside {0, 1} or NaN"


def test_c13_predict_int_dtype(submission: pd.DataFrame) -> None:
    assert pd.api.types.is_integer_dtype(submission[TARGET]), "C13: label column not int"


# --- C15 KNN distances on standardised numerics only -------------------------------------------
@pytest.fixture(scope="module")
def knn_names(
    model_mod: ModuleType,
    algo_mod: ModuleType,
    matrix: tuple[pd.DataFrame, pd.Series],
    settings: object,
) -> list[str]:
    x, y = matrix
    pipe = model_mod.make_pipeline(x, settings, algo_mod.ALGORITHMS["knn"](settings)).fit(x, y)
    return list(pipe.named_steps["preprocess"].get_feature_names_out())


def test_c15_knn_space_has_no_onehot(knn_names: list[str]) -> None:
    onehot = [n for n in knn_names if n.startswith("cat__")]
    assert onehot == [], f"C15: one-hot columns in the KNN distance space {onehot[:5]}"


def test_c15_knn_space_has_no_indicator(knn_names: list[str]) -> None:
    flags = [n for n in knn_names if INDICATOR in n]
    assert flags == [], f"C15: missing-indicator columns in the KNN distance space {flags[:5]}"


def test_c15_knn_space_keeps_tenure(knn_names: list[str]) -> None:
    assert any(n.endswith("customer_tenure_days") for n in knn_names), "C15: num_id branch absent"


# --- C16 mutual information with discrete_features ---------------------------------------------
def test_c16_discrete_mask_length(select_mod: ModuleType, fitted_pipeline: object) -> None:
    names = list(fitted_pipeline.named_steps["preprocess"].get_feature_names_out())
    assert len(select_mod.discrete_mask(names)) == len(names), "C16: mask length ≠ column count"


def test_c16_discrete_mask_marks_onehot_and_indicator(
    select_mod: ModuleType, fitted_pipeline: object
) -> None:
    names = list(fitted_pipeline.named_steps["preprocess"].get_feature_names_out())
    expected = np.array([n.startswith("cat__") or INDICATOR in n for n in names])
    assert np.array_equal(np.asarray(select_mod.discrete_mask(names), bool), expected), "C16"


def test_c16_mutual_info_receives_mask(selection_run: list[SimpleNamespace]) -> None:
    for k, rec in enumerate(selection_run):
        assert rec.mi_calls, f"C16 fold {k}: mutual_info_classif was never called"
        args, kw = rec.mi_calls[0]
        z = kw.get("X", args[0] if args else None)
        mask = kw.get("discrete_features", args[2] if len(args) > 2 else None)
        ok = mask is not None and len(np.asarray(mask)) == np.asarray(z).shape[1]
        assert ok, f"C16 fold {k}: no mask"


def test_c16_mi_index_equals_sources(
    select_mod: ModuleType,
    fitted_pipeline: object,
    matrix: tuple[pd.DataFrame, pd.Series],
    settings: object,
) -> None:
    x, y = matrix
    pre = fitted_pipeline.named_steps["preprocess"]
    names = list(pre.get_feature_names_out())
    z = _dense(pre.transform(x))
    sources = select_mod._source_columns(names, list(x.columns))
    mi = select_mod.mi_by_source(z, y, sources, settings.seed, select_mod.discrete_mask(names))
    assert set(mi.index) == set(sources), "C16: MI Series index ≠ source list"


# --- C17 measured re-delivery ------------------------------------------------------------------
def test_c17_predict_bytes_reproducible(
    predict_mod: ModuleType,
    settings: object,
    submission_path: Path,
    tmp_path_factory: pytest.TempPathFactory,
) -> None:
    """Two seeded runs into two directories write byte-identical CSVs (names may differ)."""
    again = predict_mod.predict_submission(SAMPLE, tmp_path_factory.mktemp("predict2"), settings)
    assert again.read_bytes() == submission_path.read_bytes(), "C17: submission bytes differ"


@pytest.mark.skipif(
    not (DELIVERABLES / "Homework_Group31.pdf").is_file(), reason="run `make deliver` first"
)
def test_c17_pdf_page_count_exact() -> None:
    deliver = _load_script("deliver")
    pages = deliver.page_count(DELIVERABLES / "Homework_Group31.pdf")
    assert pages == _pdf_cap(), f"C17/docs/DESIGN.md: exactly {_pdf_cap()} pages, got {pages}"


# --- C18 share export --------------------------------------------------------------------------
@pytest.mark.skipif(not (SHARE / "docs" / "DESIGN.md").is_file(), reason="no share tree")
def test_c18_share_design_headings() -> None:
    text = (SHARE / "docs" / "DESIGN.md").read_text(encoding="utf-8")
    missing = [h for h in DESIGN_HEADINGS if not re.search(rf"^#+\s*{re.escape(h)}", text, re.M)]
    assert missing == [], f"C18: DESIGN.md lacks headings {missing}"


@pytest.mark.skipif(not SHARE.is_dir(), reason="no share tree")
def test_c18_share_tree_no_build_vocabulary() -> None:
    hits = [
        (p.relative_to(SHARE).as_posix(), tok)
        for p in _share_files()
        if p.suffix in {".py", ".md", ".toml", ".ipynb", ".txt", ".yml", ".yaml", ".cfg"}
        for tok in BUILD_VOCABULARY
        if tok in p.read_text(encoding="utf-8", errors="ignore")
    ]
    assert hits == [], f"C18: build vocabulary in the share tree {hits[:5]}"


# --- deliverables (files emitted by scripts/deliver.py; absent on a clean clone) ---------------


@pytest.mark.skipif(
    not (DELIVERABLES / "Homework_Group31.pdf").is_file(), reason="run `make deliver` first"
)
def test_deliverables_pdf_page_cap() -> None:
    deliver = _load_script("deliver")
    pages = deliver.page_count(DELIVERABLES / "Homework_Group31.pdf")
    assert pages <= _pdf_cap(), f"handin.yml pdf cap: {pages} pages"


@pytest.mark.skipif(not DELIVERABLES.is_dir(), reason="run `make deliver` first")
def test_deliverables_notebook_stem() -> None:
    assert (DELIVERABLES / "Homework_Group31.ipynb").is_file(), "DESIGN.md: Homework_Group31.ipynb"
