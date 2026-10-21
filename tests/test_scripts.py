"""Tests for the repo-local script logic: envsync drift check and deliver.py naming."""

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import nbformat
import pandas as pd
import pytest

from project.config import Settings

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _load(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


envsync = _load("envsync")


def _repo(tmp_path: Path) -> Path:
    (tmp_path / ".python-version").write_text("3.13.5\n", encoding="utf-8")
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname = "project"\ndependencies = ["pandas==3.0.3"]\n'
        '[dependency-groups]\ndev = ["Ruff"]\n',
        encoding="utf-8",
    )
    (tmp_path / "uv.lock").write_text(
        '[[package]]\nname = "project"\nversion = "0.1.0"\nsource = { editable = "." }\n\n'
        '[[package]]\nname = "pandas"\nversion = "3.0.3"\n\n'
        '[[package]]\nname = "ruff"\nversion = "0.17.0"\n',
        encoding="utf-8",
    )
    return tmp_path


def test_envsync_writes_direct_pins_in_order(tmp_path: Path) -> None:
    root = _repo(tmp_path)
    assert envsync.main(["--root", str(root)]) == 0
    text = (root / "environment.yml").read_text(encoding="utf-8")
    assert "name: machine_learning" in text
    assert "prefix:" not in text
    assert text.index("pandas==3.0.3") < text.index("ruff==0.17.0")


def test_envsync_check_fails_on_drift(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    root = _repo(tmp_path)
    assert envsync.main(["--root", str(root)]) == 0
    assert envsync.main(["--root", str(root), "--check"]) == 0
    (root / "environment.yml").write_text("name: machine_learning\n", encoding="utf-8")
    assert envsync.main(["--root", str(root), "--check"]) == 1
    assert "stale" in capsys.readouterr().out


def test_envsync_missing_lock_entry_raises(tmp_path: Path) -> None:
    root = _repo(tmp_path)
    (root / "uv.lock").write_text(
        '[[package]]\nname = "pandas"\nversion = "3.0.3"\n', encoding="utf-8"
    )
    with pytest.raises(KeyError, match="ruff"):
        envsync.build(root)


deliver = _load("deliver")


def test_deliver_handout_falls_back_to_features_md(tmp_path: Path) -> None:
    (tmp_path / "reports").mkdir()
    idea = deliver.Idea(task="homework", group="Group_31", prefix="ML")
    assert deliver.handout_md(tmp_path, idea) == tmp_path / "reports" / "features.md"
    (tmp_path / "reports" / "homework.md").write_text("x", encoding="utf-8")
    assert deliver.handout_md(tmp_path, idea) == tmp_path / "reports" / "homework.md"


def test_deliver_standalone_stem() -> None:
    named = deliver.Idea(task="t", group="Group_31", prefix="ML", handout_name="Homework_Group31")
    plain = deliver.Idea(task="t", group="Group_31", prefix="ML")
    assert deliver.standalone_name(named) == "Homework_Group31.ipynb"
    assert deliver.standalone_name(plain) == "ML_Group_31_standalone.ipynb"


benchmark = _load("benchmark")


def test_benchmark_registry_names() -> None:
    assert sorted(benchmark.REGISTRY) == ["clean", "engineer"]
    for setup in benchmark.REGISTRY.values():
        benchmark.measure("t", setup, 200, repeats=1, seed=1)


make_sample = _load("make_sample")
SAMPLE = Path(__file__).resolve().parents[1] / "data" / "sample"
SAMPLE_FILES = ("train", "test", "clientes", "sample_submission")


def test_make_sample_keeps_anomalies() -> None:
    train = pd.read_csv(SAMPLE / "train.csv", dtype=str, keep_default_na=False)
    masks = make_sample.anomaly_masks(train, Settings())
    missing = [name for name, mask in masks.items() if not mask.any()]
    assert missing == [], f"sample lacks requirements {missing}"
    months = train["purchase_date"].str[:7]
    assert months[months != ""].nunique() >= make_sample.MIN_MONTHS


def test_make_sample_is_deterministic_and_under_cap(tmp_path: Path) -> None:
    raw = SAMPLE.parent / "raw"
    if not (raw / "train.csv").is_file():
        pytest.skip("data/raw absent")
    make_sample.build(raw, tmp_path, Settings())
    for name in SAMPLE_FILES:
        assert (tmp_path / f"{name}.csv").read_bytes() == (SAMPLE / f"{name}.csv").read_bytes()
    assert sum(p.stat().st_size for p in tmp_path.glob("*.csv")) <= make_sample.BYTES_CAP


def test_strip_pkg_imports_removes_parenthesised_block() -> None:
    deliver = _load("deliver")
    block = "from project.model import (\n    A,\n    B,\n)\n"
    code = f"import os\n{block}from project.x import y\nz = 1\n"
    assert deliver.strip_pkg_imports(code, "project") == "import os\nz = 1"


def _mini_repo(root: Path) -> tuple[Path, Path]:
    pkg = root / "src" / "mini"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "a.py").write_text("A = 1\n", encoding="utf-8")
    (pkg / "b.py").write_text("from mini.a import A\nB = A + 1\n", encoding="utf-8")
    nb = nbformat.v4.new_notebook()
    nb.cells = [
        nbformat.v4.new_markdown_cell("## 1. Analysis"),
        nbformat.v4.new_code_cell("from mini.b import B\nprint(B)"),
    ]
    path = root / "nb.ipynb"
    nbformat.write(nb, path)
    return root, path


def test_build_standalone_layout_and_no_pipeline_prose(tmp_path: Path) -> None:
    root, nb_path = _mini_repo(tmp_path)
    out = deliver.build_standalone(root, "mini", nb_path, None, tmp_path / "out" / "s.ipynb")
    cells = nbformat.read(out, as_version=4).cells
    kinds = ["markdown", "markdown", "code", "markdown", "code", "markdown", "code"]
    assert [c.cell_type for c in cells] == kinds
    assert cells[0].source.startswith("## 0. Project source")
    assert cells[1].source == "### Module `mini/a.py`"
    assert cells[3].source == "### Module `mini/b.py`"
    assert cells[2].source == "A = 1"
    assert cells[4].source == "B = A + 1"
    assert cells[5].source == "## 1. Analysis"
    assert cells[6].source == "print(B)"
    text = "\n".join(c.source for c in cells)
    assert "EXPLAIN" not in text


def test_leak_hits_flag_home_path(tmp_path: Path) -> None:
    home = tmp_path / "home.txt"
    home.write_text(f"see {Path.home().as_posix()}/x", encoding="utf-8")
    clean = tmp_path / "clean.txt"
    clean.write_text("nothing to see", encoding="utf-8")
    hits = deliver.leak_hits([home, clean], tmp_path / "elsewhere")
    assert (home, "home path") in hits
    assert all(p != clean for p, _ in hits)
