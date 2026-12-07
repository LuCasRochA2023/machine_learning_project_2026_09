"""The notebook keeps the course file to the purged time folds.

preprocessing.py, the practicals' copy, holds three tools that cut random folds: outer_splitter(),
PreparedEstimator's calibration, which fits CalibratedClassifierCV on its default folds, and
CachedSearchCV given a fold count. The split check waives those lines while the file stays the
practicals' copy, so this test watches the notebook's side: no cell names outer_splitter, none sets
a calibration, and every CachedSearchCV gets the purged time folds, which purged_folds() cuts and
inner_folds() and kept_inner() pass on. It follows each cv= back through assignments, loops and
the calls of the function it sits in. No estimator turns on early stopping either: scikit-learn
draws the rows that decide when to stop at random from each fit's rows. It reads the cells with ast
and runs nothing, so it needs no course environment.
"""

import ast
import json
from pathlib import Path

import pytest

NOTEBOOK = Path(__file__).resolve().parents[1] / "Group31_RepeatPurchase.ipynb"
FOLDS, PER_FOLD = "folds", "folds per outer fold"  # a list of (fit, score) pairs; one per fold
MAKERS = {"purged_folds": FOLDS, "inner_folds": PER_FOLD}  # the notebook's purged time folds
KEEPER = "kept_inner"  # returns some of the folds it gets as its first argument
NESTED = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)


def scope_nodes(root):
    """Every node of one scope's own code; nested functions, classes and lambdas are not entered."""
    todo = list(root.body) if isinstance(root, ast.FunctionDef) else [root]
    while todo:
        node = todo.pop()
        yield node
        if not isinstance(node, NESTED + (ast.comprehension,)):
            todo.extend(ast.iter_child_nodes(node))


def part(desc, i):
    """The description of element i of a described value; None when it cannot be told."""
    if desc is None:
        return None
    kind, value = desc
    if kind == "expr" and isinstance(value, ast.Tuple | ast.List):
        plain = not any(isinstance(e, ast.Starred) for e in value.elts)
        return ("expr", value.elts[i]) if plain and i < len(value.elts) else None
    if kind == "each" and value and value[0] == "expr" and isinstance(value[1], ast.Call):
        call = value[1]
        name = call.func.id if isinstance(call.func, ast.Name) else ""
        plain = not any(isinstance(a, ast.Starred) for a in call.args)
        if name == "zip" and plain and i < len(call.args):
            return ("each", ("expr", call.args[i]))
        if name == "enumerate" and i == 1 and call.args:
            return ("each", ("expr", call.args[0]))
    return None


def bound(target, desc, name):
    """The descriptions a target binds name to; a tuple target takes each element's part."""
    if isinstance(target, ast.Name):
        return [desc] if target.id == name else []
    if isinstance(target, ast.Tuple | ast.List):
        starred = any(isinstance(e, ast.Starred) for e in target.elts)
        found = []
        for i, element in enumerate(target.elts):
            inner = element.value if isinstance(element, ast.Starred) else element
            found += bound(inner, None if starred else part(desc, i), name)
        return found
    return []


def agree(origins):
    """The one origin all bindings share; None when they differ or one is unknown."""
    found = set(origins)
    return found.pop() if len(found) == 1 and None not in found else None


def parameters(function):
    """A function's parameter names."""
    a = function.args
    named = [*a.posonlyargs, *a.args, *a.kwonlyargs, *(p for p in (a.vararg, a.kwarg) if p)]
    return [p.arg for p in named]


class Cells:
    """The notebook's code cells, parsed: where each node sits and what each name holds."""

    def __init__(self, cells):
        self.trees = [ast.parse(source) for _, source in cells]
        self.cell, self.home, self.parent = {}, {}, {}  # node: cell, enclosing function, parent
        for (number, _), tree in zip(cells, self.trees, strict=True):
            self.index(tree, number, None)
        self.defs = {}
        for node in self.cell:
            if isinstance(node, ast.FunctionDef):
                self.defs.setdefault(node.name, []).append(node)

    def index(self, node, number, home):
        """Record each node's cell, enclosing function and parent."""
        for child in ast.iter_child_nodes(node):
            self.cell[child], self.home[child], self.parent[child] = number, home, node
            self.index(child, number, child if isinstance(child, ast.FunctionDef) else home)

    def bindings(self, name, home):
        """What one scope binds name to, as descriptions; None for a binding nothing can tell."""
        found = []
        for node in (n for root in ([home] if home else self.trees) for n in scope_nodes(root)):
            if isinstance(node, ast.Assign):
                found += [d for t in node.targets for d in bound(t, ("expr", node.value), name)]
            elif isinstance(node, ast.AnnAssign | ast.NamedExpr) and node.value is not None:
                found += bound(node.target, ("expr", node.value), name)
            elif isinstance(node, ast.For | ast.AsyncFor):
                found += bound(node.target, ("each", ("expr", node.iter)), name)
            elif isinstance(node, ast.AugAssign):
                found += bound(node.target, None, name)
            elif isinstance(node, ast.withitem) and node.optional_vars is not None:
                found += bound(node.optional_vars, None, name)
            elif isinstance(node, ast.alias) and (node.asname or node.name.split(".")[0]) == name:
                found.append(None)
            elif isinstance(node, NESTED[:3] + (ast.ExceptHandler,)) and node.name == name:
                found.append(None)
        return found

    def name(self, name, home, seen):
        """The folds a name holds: a parameter's from every call, else its bindings in the scope,
        else the enclosing scope's."""
        if (name, home) in seen:
            return None
        seen = seen | {(name, home)}
        if home is not None and name in parameters(home):
            return self.argument(home, name, seen)
        found = self.bindings(name, home)
        if found:
            return agree(self.origin(desc, home, seen) for desc in found)
        return None if home is None else self.name(name, self.home.get(home), seen)

    def argument(self, function, name, seen):
        """The folds every call of a function passes as one parameter; None when one call cannot
        be read, the function is a method or shares its name, or its name is used uncalled."""
        if len(self.defs[function.name]) != 1 or isinstance(self.parent[function], ast.ClassDef):
            return None
        a = function.args
        positional = [p.arg for p in [*a.posonlyargs, *a.args]]
        defaults = dict(zip(positional[::-1], a.defaults[::-1], strict=False))
        defaults |= {p.arg: d for p, d in zip(a.kwonlyargs, a.kw_defaults, strict=True) if d}
        uses = [n for n in self.cell if isinstance(n, ast.Name) and n.id == function.name]
        called = [isinstance(self.parent[n], ast.Call) and self.parent[n].func is n for n in uses]
        if not uses or not all(called):
            return None
        origins = []
        for call in (self.parent[n] for n in uses):
            at, stars = self.home.get(call), any(isinstance(x, ast.Starred) for x in call.args)
            given = [k.value for k in call.keywords if k.arg == name]
            i = positional.index(name) if name in positional else len(call.args)
            if i < len(call.args) and not stars:
                origins.append(self.expression(call.args[i], at, seen))
            elif given:
                origins.append(self.expression(given[0], at, seen))
            elif stars or any(k.arg is None for k in call.keywords) or name not in defaults:
                return None
            else:
                origins.append(self.expression(defaults[name], self.home.get(function), seen))
        return agree(origins)

    def origin(self, desc, home, seen):
        """FOLDS or PER_FOLD when a description holds the purged time folds, else None."""
        if desc is None:
            return None
        kind, value = desc
        if kind == "each":
            return FOLDS if self.origin(value, home, seen) == PER_FOLD else None
        return self.expression(value, home, seen)

    def expression(self, node, home, seen):
        """FOLDS or PER_FOLD when an expression holds the purged time folds, else None."""
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in MAKERS:
                return MAKERS[node.func.id]
            first = node.args[0] if node.args else None
            if node.func.id == KEEPER and first is not None and not isinstance(first, ast.Starred):
                return FOLDS if self.expression(first, home, seen) == FOLDS else None
            return None
        if isinstance(node, ast.Name):
            return self.name(node.id, home, seen)
        if isinstance(node, ast.Subscript):
            whole = self.expression(node.value, home, seen)
            if isinstance(node.slice, ast.Slice):
                return whole
            return FOLDS if whole == PER_FOLD else None
        return None


def spelled(node):
    """The identifiers a node spells: a name, an attribute, an imported name, a string."""
    if isinstance(node, ast.Name):
        return {node.id}
    if isinstance(node, ast.Attribute):
        return {node.attr}
    if isinstance(node, ast.alias):
        return {node.name.split(".")[-1]}
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return {node.value}
    return set()


def sets(node, name, off):
    """Whether a node sets name to anything but off: a keyword, a grid key or an attribute."""
    if isinstance(node, ast.keyword) and node.arg == name:
        return not (isinstance(node.value, ast.Constant) and node.value.value is off)
    if isinstance(node, ast.Dict):
        keys = [k.value for k in node.keys if isinstance(k, ast.Constant)]
        return any(isinstance(k, str) and k.split("__")[-1] == name for k in keys)
    return isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Store) and node.attr == name


def sets_calibration(node):
    """Whether a node sets a calibration: a keyword, a grid key or an attribute."""
    return sets(node, "calibration", None)


def sets_early_stopping(node):
    """Whether a node turns early stopping on: a keyword, a grid key or an attribute."""
    return sets(node, "early_stopping", False)


def findings(cells):
    """Each place the cells reach the course file's random folds, and the searches checked."""
    parsed = Cells(cells)
    imported = [a for a in parsed.cell if isinstance(a, ast.alias) and a.name == "CachedSearchCV"]
    search = {"CachedSearchCV"} | {a.asname for a in imported if a.asname}
    found, checked = [], 0
    for node in parsed.cell:
        where = f"cell {parsed.cell[node]}, line {getattr(node, 'lineno', '?')}"
        if "outer_splitter" in spelled(node):
            found.append(f"{where}: outer_splitter, which cuts random folds")
        if sets_calibration(node):
            found.append(f"{where}: a calibration, whose folds are random")
        if sets_early_stopping(node):
            found.append(f"{where}: early stopping, whose stopping rows are random")
        if isinstance(node, ast.Call) and spelled(node.func) & search:
            checked += 1
            cv = [k.value for k in node.keywords if k.arg == "cv"]
            held = parsed.expression(cv[0], parsed.home.get(node), frozenset()) if cv else None
            if len(cv) != 1 or held != FOLDS:
                found.append(f"{where}: CachedSearchCV gets folds other than the purged time folds")
        elif isinstance(node, ast.Name | ast.Attribute) and spelled(node) & search:
            call = parsed.parent[node]
            if not (isinstance(call, ast.Call) and call.func is node):
                found.append(f"{where}: CachedSearchCV used other than in a call")
    return found, checked


def notebook_cells():
    """The notebook's code cells as (cell number, source)."""
    cells = json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]
    return [(i, "".join(c["source"])) for i, c in enumerate(cells) if c["cell_type"] == "code"]


def test_the_notebook_keeps_the_course_file_to_the_purged_time_folds():
    found, checked = findings(notebook_cells())
    assert not found, "\n".join(found)
    assert checked, "the notebook calls no CachedSearchCV, so nothing was checked"


# A small notebook that passes, and one cell for each way to fail it
CLEAN = [
    "from preprocessing import CachedSearchCV, PreparedEstimator",
    "splits = purged_folds(day)\ninner = inner_folds(day, splits)",
    "def searched(candidate, grid, X, y, inner):\n"
    "    return CachedSearchCV(candidate, grid, scoring='roc_auc', cv=inner, refit=False)",
    "def benchmark(splits, inner, floor=150):\n"
    "    for (train, valid), folds in zip(splits, inner, strict=True):\n"
    "        kept = kept_inner(folds, floor)\n"
    "        searched(PreparedEstimator(r, m, calibration=None), {}, X, y, kept)",
    "benchmark(splits, inner)\nbenchmark(splits[:2], inner[:2])",
    "boosting = HistGradientBoostingClassifier(early_stopping=False)",
]
BROKEN = {
    "outer_splitter is called": "folds = outer_splitter('classification', 5, 42)",
    "a calibration is set": "PreparedEstimator(r, m, calibration='sigmoid')",
    "a calibration is searched": "grid = {'preprocessor__calibration': ['sigmoid']}",
    "a calibration is set later": "model.set_params(calibration='isotonic')",
    "a fold count": "CachedSearchCV(c, g, scoring='roc_auc', cv=5)",
    "every outer fold's folds at once": "CachedSearchCV(c, g, scoring='roc_auc', cv=inner)",
    "random folds passed down": "benchmark(splits, [KFold(3)] * 5)",
    "an alias": "from preprocessing import CachedSearchCV as Search\nSearch(c, g, cv=3)",
    "the search as a value": "make = CachedSearchCV",
    "early stopping is on": "mlp = MLPClassifier(early_stopping=True)",
    "early stopping is searched": "grid = {'estimator__early_stopping': [True, False]}",
    "early stopping is set later": "mlp.early_stopping = True",
}


def test_the_clean_cells_pass():
    found, checked = findings(list(enumerate(CLEAN)))
    assert (found, checked) == ([], 1)


@pytest.mark.parametrize("cell", list(BROKEN.values()), ids=list(BROKEN))
def test_each_way_to_reach_random_folds_fails(cell):
    found, _ = findings(list(enumerate([*CLEAN, cell])))
    assert found  # folds passed down fail at the search they reach, the rest at the added cell
