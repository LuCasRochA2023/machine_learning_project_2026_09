"""Coursework deliverables — zip-first, flattened standalone notebook, PDF and slides, all checked.

Reads ``handin.yml`` keys ``deliverables``, ``group``, ``prefix`` (default: task), ``notebook``
(default: newest ``notebooks/*.ipynb``), ``handout_name`` (replaces ``<Prefix>_<group>`` as the file
stem when set) and ``submission_prefix`` (``--next-submission`` prints the next free
``<submission_prefix>NN.csv`` under ``reports/submissions/`` for ``make predict``) and builds, under
``--out``:

* ``zip``                 ``<Prefix>_<group>.zip`` = executed deliverable notebook + ``src/`` +
                          ``pyproject.toml`` + ``uv.lock`` + ``data/sample/``.
* ``notebook_standalone`` ``<Prefix>_<group>_standalone.ipynb``: one intro markdown cell, then a
                          header + code cell per ``src`` module in import order with package
                          imports removed, then the notebook's own cells.
* ``pdf:<max_pages>``     ``<Prefix>_<group>.pdf`` from ``reports/<task>.md`` via pandoc.
* ``slides:<max_slides>`` ``<Prefix>_<group>_slides.pdf`` from ``reports/<task>-slides.md``, Marp.
* ``kaggle_csv:<rows>``   produced by ``make predict``, not here.

Every notebook is executed in a fresh kernel (nbclient, the engine behind ``nbconvert --execute``,
with the kernel cwd pinned to the repo root). Page and slide counts are checked against the caps
(PyMuPDF, already a dependency, instead of pypdf); every output is scanned for local leaks
(repo-root path, home path, user name). Exit 1 names the offending file on a cap or leak hit;
exit 3 when pandoc or Marp is missing (the missing tool is logged).

Usage: ``uv run python scripts/deliver.py --idea handin.yml --out deliverables [--root .]``
"""

from __future__ import annotations

import argparse
import getpass
import logging
import os
import re
import shutil
import subprocess
import sys
import tomllib
import unicodedata
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import nbformat
import pymupdf
from nbclient import NotebookClient

log = logging.getLogger("deliver")
ZERO_WIDTH = re.compile(
    "[\\s" + "".join(chr(c) for c in (0x200B, 0x200C, 0x200D, 0x2060, 0xFEFF, 0x00AD)) + "]+"
)
EXEC_TIMEOUT_S = 600
STANDALONE_INTRO = (
    "## 0. Project source (inlined so this notebook runs standalone)\n"
    "The analysis starts at section 1 below; these cells define the project modules "
    "the analysis calls."
)


@dataclass(frozen=True)
class Idea:
    """Deliverable keys read from handin.yml."""

    task: str
    group: str
    prefix: str
    deliverables: list[tuple[str, int | None]] = field(default_factory=list)
    notebook: str | None = None
    handout_name: str | None = None
    submission_prefix: str | None = None


def base_name(idea: Idea) -> str:
    """File stem of the deliverables: ``handout_name`` when set, else ``<prefix>_<group>``."""
    return idea.handout_name or f"{idea.prefix}_{idea.group}"


def standalone_name(idea: Idea) -> str:
    """Standalone notebook name: ``<handout_name>.ipynb`` (brief naming) or ``*_standalone``."""
    suffix = "" if idea.handout_name else "_standalone"
    return f"{base_name(idea)}{suffix}.ipynb"


def next_submission_name(root: Path, prefix: str, width: int = 2) -> str:
    """Next free ``<prefix>NN.csv`` under ``reports/submissions/`` (NN zero-padded, starts at 01).

    Args:
        root: repository root.
        prefix: e.g. ``ML_Group_31_Version``.
        width: digits of NN.

    Returns:
        File name only, e.g. ``ML_Group_31_Version03.csv``.
    """
    pat = re.compile(rf"^{re.escape(prefix)}(\d+)\.csv$")
    used = [
        int(m.group(1))
        for p in (root / "reports" / "submissions").glob("*.csv")
        if (m := pat.match(p.name))
    ]
    return f"{prefix}{(max(used) + 1 if used else 1):0{width}d}.csv"


def kv_lines(path: Path) -> dict[str, str]:
    """``key: value`` lines of a Markdown form, first occurrence wins."""
    out: dict[str, str] = {}
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            m = re.match(r"^([a-z_]+):\s*(.+?)\s*$", line.strip())
            if m and m.group(1) not in out:
                out[m.group(1)] = m.group(2).strip("`")
    return out


def parse_deliverables(spec: str) -> list[tuple[str, int | None]]:
    """``zip | notebook_standalone | pdf:12 | slides:15 | kaggle_csv:1000`` → (kind, cap) list."""
    items: list[tuple[str, int | None]] = []
    for tok in re.split(r"[|,\s]+", spec.strip()):
        if not tok:
            continue
        kind, _, cap = tok.partition(":")
        items.append((kind, int(cap) if cap else None))
    return items


def read_idea(root: Path, idea_path: Path) -> Idea:
    """Idea with ``task:`` from the settings file (fallback: directory name)."""
    kv = kv_lines(idea_path)
    task = kv.get("task") or root.name
    group = kv.get("group", "Group_XX")
    return Idea(
        task=task,
        group=group,
        prefix=kv.get("prefix", task),
        deliverables=parse_deliverables(kv.get("deliverables", "zip notebook_standalone")),
        notebook=kv.get("notebook"),
        handout_name=kv.get("handout_name"),
        submission_prefix=kv.get("submission_prefix"),
    )


def package_name(root: Path) -> str:
    """Import name of the project package from pyproject.toml."""
    data = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    return str(data["project"]["name"]).replace("-", "_")


def find_notebook(root: Path, declared: str | None) -> Path:
    """The declared notebook, else the newest notebooks/*.ipynb."""
    if declared:
        p = root / declared
        if not p.is_file():
            raise FileNotFoundError(f"handin.yml notebook not found: {p}")
        return p
    nbs = sorted((root / "notebooks").glob("*.ipynb"), key=lambda p: p.stat().st_mtime)
    if not nbs:
        raise FileNotFoundError("no notebooks/*.ipynb and no `notebook:` key in handin.yml")
    return nbs[-1]


# --- standalone notebook --------------------------------------------------------------------
def module_order(pkg_dir: Path, pkg: str) -> list[Path]:
    """Package modules in dependency order (intra-package imports first); ties alphabetical."""
    mods = {p.stem: p for p in sorted(pkg_dir.glob("*.py")) if p.stem != "__init__"}
    deps: dict[str, set[str]] = {}
    pat = re.compile(rf"^\s*(?:from\s+(?:\.|{pkg}\.)(\w+)|import\s+{pkg}\.(\w+))", re.M)
    for name, p in mods.items():
        found = {a or b for a, b in pat.findall(p.read_text(encoding="utf-8"))}
        deps[name] = {d for d in found if d in mods and d != name}
    order: list[str] = []
    while len(order) < len(mods):
        ready = sorted(n for n in mods if n not in order and deps[n] <= set(order))
        if not ready:
            ready = sorted(n for n in mods if n not in order)[:1]
        order += ready
    return [mods[n] for n in order]


def strip_pkg_imports(code: str, pkg: str) -> str:
    """Remove lines importing the project package or relative modules; the code is inlined above."""
    pat = re.compile(
        rf"^[ \t]*(from\s+(\.|{pkg})\S*\s+import\s+(\([^)]*\)|.*)|"
        rf"import\s+{pkg}(\.\S+)?(\s+as\s+\w+)?)[ \t]*(?:\n|$)",
        re.M,
    )
    return pat.sub("", code).strip("\n")


def build_standalone(root: Path, pkg: str, notebook: Path, explain: Path | None, out: Path) -> Path:
    """Write the unexecuted flattened notebook and return its path.

    Layout: one intro markdown cell, a header + code cell per module, the notebook's own cells.
    ``explain`` is unused (kept for signature compatibility); no pipeline prose is inlined.
    """
    nb = nbformat.v4.new_notebook()
    nb.cells = [nbformat.v4.new_markdown_cell(STANDALONE_INTRO)]
    for mod in module_order(root / "src" / pkg, pkg):
        code = strip_pkg_imports(mod.read_text(encoding="utf-8"), pkg)
        nb.cells.append(nbformat.v4.new_markdown_cell(f"### Module `{pkg}/{mod.name}`"))
        nb.cells.append(nbformat.v4.new_code_cell(code))
    src_nb = nbformat.read(notebook, as_version=4)
    for cell in src_nb.cells:
        if cell.cell_type == "code":
            cell.source = strip_pkg_imports(cell.source, pkg)
            cell.outputs, cell.execution_count = [], None
        nb.cells.append(cell)
    nb.metadata["kernelspec"] = {
        "name": "python3",
        "display_name": "Python 3",
        "language": "python",
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    nbformat.write(nb, out)
    return out


def execute_notebook(nb: Path, out_dir: Path, out_name: str, cwd: Path) -> Path:
    """Run the notebook in a fresh ``python3`` kernel whose working directory is the repo root.

    nbclient is what ``jupyter nbconvert --execute`` drives; calling it directly is the only way to
    pin the kernel's cwd to the root (the CLI uses the notebook's directory), so relative data
    paths resolve the same way for the deliverable and the flattened notebook. ``src/`` is put on
    PYTHONPATH so the package resolves even before an editable install. Raises on a cell error.
    """
    log.info("executing %s", nb.name)
    os.environ["PYTHONPATH"] = str(cwd / "src") + os.pathsep + os.environ.get("PYTHONPATH", "")
    node = nbformat.read(nb, as_version=4)
    client = NotebookClient(
        node,
        kernel_name="python3",
        timeout=EXEC_TIMEOUT_S,
        resources={"metadata": {"path": str(cwd)}},
    )
    try:
        client.execute()
    except Exception as e:  # nbclient raises CellExecutionError and kernel errors
        raise RuntimeError(f"notebook execution failed for {nb}: {str(e)[-2000:]}") from e
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / out_name
    nbformat.write(node, out)
    return out


# --- zip, pdf, slides -----------------------------------------------------------------------
def build_zip(root: Path, executed_nb: Path, out: Path) -> Path:
    """Zip the executed notebook, src/, pyproject.toml, uv.lock and data/sample/."""
    skip = {"__pycache__", ".ipynb_checkpoints"}
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(executed_nb, executed_nb.name)
        for name in ("pyproject.toml", "uv.lock"):
            if (root / name).is_file():
                z.write(root / name, name)
        for folder in ("src", "data/sample"):
            for p in sorted((root / folder).rglob("*")):
                if p.is_file() and not (skip & set(p.parts)):
                    z.write(p, p.relative_to(root).as_posix())
    return out


def tool_path(*names: str) -> str | None:
    """First executable on PATH among names."""
    for n in names:
        if shutil.which(n):
            return n
    return None


def handout_md(root: Path, idea: Idea) -> Path:
    """Handout source: ``reports/<task>.md`` when present, else the standing ``features.md``."""
    named = root / "reports" / f"{idea.task}.md"
    return named if named.is_file() else root / "reports" / "features.md"


def render_pdf(md: Path, out: Path) -> Path | None:
    """pandoc with the first PDF engine on PATH; None when pandoc or every engine is missing."""
    engine = tool_path("typst", "xelatex", "pdflatex", "wkhtmltopdf", "weasyprint")
    if not shutil.which("pandoc") or not engine:
        return None
    subprocess.run(["pandoc", str(md), "-o", str(out), f"--pdf-engine={engine}"], check=True)
    return out


def render_slides(md: Path, out: Path) -> Path | None:
    """Marp CLI to PDF; None when marp is missing."""
    marp = tool_path("marp", "marp.cmd")
    if not marp:
        return None
    subprocess.run([marp, str(md), "--pdf", "--allow-local-files", "-o", str(out)], check=True)
    return out


def page_count(pdf: Path) -> int:
    """Pages in a PDF (PyMuPDF)."""
    return pymupdf.open(pdf).page_count


# --- checks ---------------------------------------------------------------------------------
def norm(text: str) -> str:
    """NFKC, case-fold, strip whitespace and zero-width characters."""
    return ZERO_WIDTH.sub("", unicodedata.normalize("NFKC", text).casefold())


def text_of(path: Path) -> str:
    """Searchable text of an output: notebook cells, PDF text, zip text members, or the file."""
    if path.suffix == ".ipynb":
        nb = nbformat.read(path, as_version=4)
        return "\n".join(c.source for c in nb.cells)
    if path.suffix == ".pdf":
        return "\n".join(page.get_text() for page in pymupdf.open(path))
    if path.suffix == ".zip":
        with zipfile.ZipFile(path) as z:
            return "\n".join(
                z.read(n).decode("utf-8", "ignore")
                for n in z.namelist()
                if n.endswith((".py", ".ipynb", ".md", ".toml", ".txt", ".csv", ".lock"))
            )
    return path.read_text(encoding="utf-8", errors="ignore")


def leak_strings(root: Path) -> dict[str, str]:
    """Leak class -> normalised needle: local paths and user name."""
    needles = {
        "repo-root path": root.resolve().as_posix(),
        "home path": Path.home().as_posix(),
        "user name": getpass.getuser(),
    }
    return {k: norm(v) for k, v in needles.items() if v}


def leak_hits(outputs: list[Path], root: Path) -> list[tuple[Path, str]]:
    """(file, leak class) for every local-path or marker leak; never returns the string itself."""
    needles = leak_strings(root)
    hits: list[tuple[Path, str]] = []
    for p in outputs:
        body = norm(text_of(p))
        hits += [(p, cls) for cls, n in needles.items() if n in body]
    return hits


# --- main -----------------------------------------------------------------------------------
def _notebooks(root: Path, idea: Idea, out_dir: Path, kinds: dict) -> list[Path]:
    """Execute the notebook; build the declared zip and standalone variants."""
    base = base_name(idea)
    nb = find_notebook(root, idea.notebook)
    executed = execute_notebook(nb, out_dir, f"{base}_notebook.ipynb", root)
    outputs: list[Path] = []
    if "zip" in kinds:
        outputs.append(build_zip(root, executed, out_dir / f"{base}.zip"))
    if "notebook_standalone" in kinds:
        raw = build_standalone(
            root, package_name(root), nb, None, out_dir / f"{base}_standalone_raw.ipynb"
        )
        outputs.append(execute_notebook(raw, out_dir, standalone_name(idea), root))
        raw.unlink()
    executed.unlink() if "zip" in kinds else outputs.append(executed)
    return outputs


def _rendered(
    path: Path | None, cap: int, unit: str, missing: str
) -> tuple[list[Path], list[str], list[str]]:
    """Outputs, cap failures and missing-renderer notices for one rendered deliverable."""
    if path is None:
        return [], [], [missing]
    over = bool(cap) and page_count(path) > cap
    return [path], ([f"{path}: {page_count(path)} {unit} > cap {cap}"] if over else []), []


def _check_outputs(root: Path, outputs: list[Path]) -> list[str]:
    """Failure lines for local leaks in the built files."""
    return [f"{p}: local leak ({cls}) present" for p, cls in leak_hits(outputs, root)]


def deliver(root: Path, idea: Idea, out_dir: Path) -> tuple[list[Path], list[str], list[str]]:
    """Build every deliverable. Returns (outputs, failures, notices)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    base = base_name(idea)
    outputs: list[Path] = []
    failures: list[str] = []
    notices: list[str] = []
    kinds = dict(idea.deliverables)
    if "zip" in kinds or "notebook_standalone" in kinds:
        outputs += _notebooks(root, idea, out_dir, kinds)
    parts = []
    if "pdf" in kinds:
        pdf = render_pdf(handout_md(root, idea), out_dir / f"{base}.pdf")
        engines = "pandoc with a PDF engine (typst, xelatex, pdflatex, wkhtmltopdf, weasyprint)"
        parts.append(_rendered(pdf, kinds["pdf"], "pages", engines))
    if "slides" in kinds:
        src = root / "reports" / f"{idea.task}-slides.md"
        slides = render_slides(src, out_dir / f"{base}_slides.pdf")
        parts.append(_rendered(slides, kinds["slides"], "slides", "Marp CLI (@marp-team/marp-cli)"))
    for out, fail, dec in parts:
        outputs, failures, notices = outputs + out, failures + fail, notices + dec
    return outputs, failures, notices


def main(argv: list[str] | None = None) -> int:
    """CLI entry point: 0 ok, 1 cap or leak hit, 2 input error, 3 renderer missing."""
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--idea", type=Path, default=Path("handin.yml"))
    ap.add_argument("--out", type=Path, default=Path("deliverables"))
    ap.add_argument("--root", type=Path, default=Path("."))
    ap.add_argument(
        "--next-submission",
        action="store_true",
        help="print the next free <submission_prefix>NN.csv name and exit",
    )
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    root = a.root.resolve()
    idea = read_idea(root, a.idea if a.idea.is_absolute() else root / a.idea)
    if a.next_submission:
        if not idea.submission_prefix:
            log.error("handin.yml has no `submission_prefix:` key")
            return 2
        print(next_submission_name(root, idea.submission_prefix))
        return 0
    out_dir = a.out if a.out.is_absolute() else root / a.out
    try:
        outputs, failures, notices = deliver(root, idea, out_dir)
    except (FileNotFoundError, RuntimeError) as e:
        log.error("%s", e)
        return 2
    failures += _check_outputs(root, outputs)
    for f in failures:
        log.error("FAIL %s", f)
    for p in outputs:
        log.info("built %s (%d bytes)", p, p.stat().st_size)
    if notices:
        log.error("missing renderer for a declared deliverable: %s", "; ".join(notices))
        return 3
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
