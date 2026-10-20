"""Contract tests C1-C14 (docs/DESIGN.md): one assertion per test, names carry the contract id.

``project.config`` is required at module level; every other module is imported through
``pytest.importorskip`` inside a fixture. Fixtures read ``data/sample/`` only. Hand values in C11
are derived in comments; 0.7173 is quoted from contract C11 (docs/DESIGN.md).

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
from types import ModuleType

import numpy as np
import pandas as pd
import pandera.pandas as pa
import pytest

cfg = pytest.importorskip("project.config")

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "data" / "sample"
SRC = ROOT / "src" / "project"
IDEA = ROOT / "handin.yml"
DELIVERABLES = ROOT / "deliverables"
SAMPLE_BYTES_CAP = 1_048_576  # docs/DESIGN.md 3b sample table

TARGET = "repeat_purchase_90d"
ROW_KEY = "ID"
GROUP = "customer_id"
DATE = "purchase_date"
IDENTIFIERS = {ROW_KEY, GROUP, DATE, "random_noise", "document_series"}  # contract C5
SUBMISSION_COLUMNS = [ROW_KEY, TARGET]  # contract C13 (docs/DESIGN.md)
CLIENTES_ADMITTED = {"country_or_region", "commercial_region", "island"}  # design note 3b
DERIVED = {"month", "weekday"}  # design note 3b (docs/DESIGN.md), purchase_date row
NUM_STEPS = ["impute", "log1p", "scale"]  # contract C9 (docs/DESIGN.md)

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
def matrix(
    feat_mod: ModuleType, engineered: pd.DataFrame, settings: object
) -> tuple[pd.DataFrame, pd.Series]:
    x, y = feat_mod.build_matrix(engineered, settings)
    return x, y


@pytest.fixture(scope="module")
def dates(engineered: pd.DataFrame) -> pd.Series:
    return engineered[DATE].reset_index(drop=True)


@pytest.fixture(scope="module")
def customers(engineered: pd.DataFrame) -> pd.Series:
    return engineered[GROUP].reset_index(drop=True)


@pytest.fixture(scope="module")
def time_splitter(split_mod: ModuleType, settings: object) -> object:
    return split_mod.TimeBlockSplit(n_blocks=settings.n_blocks, embargo_days=settings.embargo_days)


@pytest.fixture(scope="module")
def fitted_pipeline(
    model_mod: ModuleType, matrix: tuple[pd.DataFrame, pd.Series], settings: object
) -> object:
    x, y = matrix
    return model_mod.make_pipeline(x, settings).fit(x, y)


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
    assert raw.clientes[GROUP].is_unique, "C1: clientes customer_id unique (docs/DESIGN.md)"


# --- C2 sentinels -----------------------------------------------------------------------------
def test_c2_sample_holds_sentinels(raw: object, settings: object) -> None:
    present = (raw.train[list(settings.sentinel_columns)].max() >= 1e8).all()
    assert present, "C2: data/sample must hold ≥ 1 sentinel row per column"


def test_c2_no_sentinel_after_clean_train(clean_train: pd.DataFrame, settings: object) -> None:
    peak = clean_train[NUMERIC_PREDICTORS].abs().max()
    assert (peak < settings.sentinel_cap).all(), f"C2: value ≥ cap after clean in {peak.idxmax()}"


def test_c2_no_sentinel_after_clean_test(clean_test: pd.DataFrame, settings: object) -> None:
    peak = clean_test[NUMERIC_PREDICTORS].abs().max()
    assert (peak < settings.sentinel_cap).all(), f"C2: value ≥ cap after clean in {peak.idxmax()}"


# --- C3 all-null rows ---------------------------------------------------------------------------
def test_c3_all_null_rows_dropped(raw: object, clean_train: pd.DataFrame) -> None:
    predictors = [c for c in raw.train.columns if c not in {ROW_KEY, GROUP, TARGET}]
    n_all_null = int(raw.train[predictors].isna().all(axis=1).sum())
    assert len(clean_train) == len(raw.train) - n_all_null, "C3: drop exactly the all-null rows"


def test_c3_no_all_null_row_remains(clean_train: pd.DataFrame) -> None:
    predictors = [c for c in clean_train.columns if c not in {ROW_KEY, GROUP, TARGET}]
    assert not clean_train[predictors].isna().all(axis=1).any(), "C3: all-null row after clean"


# --- C4 negatives -------------------------------------------------------------------------------
def test_c4_bounds_hold(clean_train: pd.DataFrame, settings: object) -> None:
    bad = [c for c in settings.nonneg_columns if (clean_train[c].dropna() < 0).any()]
    assert bad == [], f"C4: negative values survive clean in {bad}"


def test_c4_clean_does_not_mutate_input(
    data_mod: ModuleType, raw: object, settings: object
) -> None:
    before = raw.train.copy(deep=True)
    data_mod.clean(raw.train, settings)
    pd.testing.assert_frame_equal(raw.train, before)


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


# --- C8 split -----------------------------------------------------------------------------------
def test_c8_time_embargo(
    matrix: tuple[pd.DataFrame, pd.Series],
    time_splitter: object,
    dates: pd.Series,
    settings: object,
) -> None:
    x, y = matrix
    gap = pd.Timedelta(days=settings.embargo_days)
    folds = list(time_splitter.split(x, y, groups=dates))
    violations = [
        k
        for k, (tr, va) in enumerate(folds)
        if not dates.iloc[tr].max() + gap < dates.iloc[va].min()
    ]
    assert violations == [], f"C8: max(train) + {settings.embargo_days} d ≥ min(valid) in folds"


def test_c8_time_fold_count(
    matrix: tuple[pd.DataFrame, pd.Series],
    time_splitter: object,
    dates: pd.Series,
    settings: object,
) -> None:
    x, y = matrix
    assert len(list(time_splitter.split(x, y, groups=dates))) == settings.n_blocks - 1


def test_c8_time_indices_disjoint(
    matrix: tuple[pd.DataFrame, pd.Series], time_splitter: object, dates: pd.Series
) -> None:
    x, y = matrix
    folds = enumerate(time_splitter.split(x, y, groups=dates))
    overlap = [k for k, (tr, va) in folds if set(tr) & set(va)]
    assert overlap == [], f"C8: train/valid rows overlap in folds {overlap}"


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


# --- C9 pipeline ---------------------------------------------------------------------------------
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


# --- C10 selection --------------------------------------------------------------------------------
def test_c10_controls_never_retained(
    select_mod: ModuleType,
    feat_mod: ModuleType,
    engineered: pd.DataFrame,
    time_splitter: object,
    dates: pd.Series,
    settings: object,
) -> None:
    x, y = feat_mod.build_matrix(engineered, settings, controls=True)
    controls = ["random_noise", "shadow"]
    leaked = []
    for k, (tr, _) in enumerate(time_splitter.split(x, y, groups=dates)):
        kept, imp = select_mod.select_with_importance(
            x.iloc[tr], y.iloc[tr], dates.iloc[tr], settings
        )
        floor = imp.reindex(controls).max()  # NaN when RFECV dropped both controls
        below = [c for c in kept if not pd.isna(floor) and not imp[c] > floor]
        if set(kept) & set(controls) or below:
            leaked.append(k)
    assert leaked == [], f"C10: controls retained or retained feature <= controls in {leaked}"


def test_c10_signature_fold_train_only(select_mod: ModuleType) -> None:
    names = set(inspect.signature(select_mod.select_features).parameters)
    assert names <= {"X_train", "y_train", "dates_train", "settings"}, f"C10: {names}"


# --- C11 metric -----------------------------------------------------------------------------------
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
    # p = 0.5592 (train positive rate) → 0.7173 (contract C11, docs/DESIGN.md)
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


# --- C12 threshold --------------------------------------------------------------------------------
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
def submission(
    predict_mod: ModuleType, settings: object, tmp_path_factory: pytest.TempPathFactory
) -> pd.DataFrame:
    out = tmp_path_factory.mktemp("predict")
    path = predict_mod.predict_submission(SAMPLE, out, settings)
    prefix = re.escape(_idea_value("submission_prefix"))
    assert re.fullmatch(rf"{prefix}\d{{2}}\.csv", path.name), f"C13: file name {path.name}"
    return pd.read_csv(path)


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
