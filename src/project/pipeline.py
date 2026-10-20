"""End-to-end run: load -> clean -> engineer -> selection + nested-τ OOF on both splitters.

Run: ``python -m project.pipeline --data data/sample --out reports``
Writes ``oof.md`` and ``feature_importance.md`` and logs one ``measured:`` line per threshold of
design note 3c. Violations are reported in ``oof.md``; the run still exits 0 so that
``make reproduce`` stays deterministic on the small sample;
the caller decides what to do with a violation.
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

from project.config import Settings
from project.data import DATE, GROUP, ROW_KEY, clean, load_raw
from project.features import build_matrix, engineer
from project.model import EstimatorFactory, OOFResult, baseline_f1, oof_predict, tune_threshold
from project.select import consensus, permutation_report, select_features, write_importance_report
from project.split import make_group_splitter, primary_splitter

LOG = logging.getLogger(__name__)
TAU_BOUNDS = (0.01, 0.99)
NEAR_BOUND = 0.05


@dataclass(frozen=True)
class Prepared:
    """Cleaned, engineered train and test matrices (positional, index reset)."""

    x: pd.DataFrame
    y: pd.Series
    dates: pd.Series
    customers: pd.Series
    x_test: pd.DataFrame
    test_ids: pd.Series


@dataclass(frozen=True)
class RunResult:
    """Everything ``main`` and ``predict`` need from one OOF run."""

    primary: OOFResult
    secondary: OOFResult | None
    features: list[str]
    tau: float
    y: pd.Series


def prepare(data_dir: Path, settings: Settings) -> Prepared:
    """Load, clean and engineer train and test with the same row-wise rules (O(n)).

    Args:
        data_dir: Directory holding the raw files.
        settings: Cleaning and feature settings.

    Returns:
        The prepared train matrix, target, dates, customers and test matrix.
    """
    raw = load_raw(data_dir)
    train = engineer(clean(raw.train, settings), raw.clientes, settings)
    test = engineer(clean(raw.test, settings), raw.clientes, settings)
    x, y = build_matrix(train, settings, controls=True)
    x_test, _ = build_matrix(test, settings, controls=True)
    if y is None:
        raise ValueError("prepare: train has no target column")
    return Prepared(
        x=x.reset_index(drop=True),
        y=y.reset_index(drop=True),
        dates=train[DATE].reset_index(drop=True),
        customers=train[GROUP].reset_index(drop=True),
        x_test=x_test.reset_index(drop=True),
        test_ids=test[ROW_KEY].reset_index(drop=True),
    )


def primary_groups(prep: Prepared, settings: Settings) -> pd.Series:
    """Group labels the primary splitter cuts on: customers for ``group``, dates otherwise.

    Args:
        prep: Prepared matrices.
        settings: Provides the primary splitter choice.

    Returns:
        The customer or date series aligned with ``prep.x``.
    """
    return prep.customers if settings.primary_splitter == "group" else prep.dates


def run_oof(
    prep: Prepared,
    settings: Settings,
    with_secondary: bool = True,
    factory: EstimatorFactory | None = None,
) -> RunResult:
    """Run the nested OOF loop on the primary (and optionally secondary) splitter.

    Args:
        prep: Prepared train and test matrices.
        settings: Seed, tables and splitter parameters.
        with_secondary: Also run the group splitter; False when only consensus and τ are needed.
        factory: Estimator factory (None = logistic regression); selection runs in every fold.

    Returns:
        The primary and optional secondary OOF results, consensus features and pooled τ.
    """
    selector = partial(select_features, settings=settings)
    args = (prep.x, prep.y)
    primary = oof_predict(
        *args,
        primary_splitter(settings),
        primary_groups(prep, settings),
        prep.dates,
        settings,
        selector,
        factory,
    )
    secondary = None
    if with_secondary:
        other = make_group_splitter(settings)
        secondary = oof_predict(
            *args, other, prep.customers, prep.dates, settings, selector, factory
        )
    seen = ~np.isnan(primary.proba)
    tau = tune_threshold(primary.proba[seen], prep.y.to_numpy()[seen])
    features = consensus(primary.selected)
    return RunResult(primary, secondary, features, tau, prep.y)


def threshold_lines(res: RunResult, settings: Settings) -> list[str]:
    """Return the ``measured:`` lines for the design-note-3c thresholds.

    Args:
        res: Result of ``run_oof``.
        settings: Provides the threshold values quoted in the lines.

    Returns:
        One ``measured:`` line per threshold quantity.
    """
    taus = res.primary.thresholds
    seen = ~np.isnan(res.primary.proba)
    base = baseline_f1(res.y.to_numpy()[seen])
    at_bound = [t for t in taus if t <= TAU_BOUNDS[0] or t >= TAU_BOUNDS[1]]
    near = [
        k + 1
        for k, t in enumerate(taus)
        if t <= TAU_BOUNDS[0] + NEAR_BOUND or t >= TAU_BOUNDS[1] - NEAR_BOUND
    ]
    sec = "n/a" if res.secondary is None else f"{res.secondary.f1:.4f}"
    return [
        f"measured: oof_f1_primary = {res.primary.f1:.4f} "
        f"(design note 3c expects > {settings.baseline_f1}; constant-positive on validated rows "
        f"{base:.4f})",
        f"measured: tau_per_fold = {[round(t, 2) for t in taus]} "
        f"(design note 3c expects all in (0, 1), none at {TAU_BOUNDS}; at bound: {at_bound}; "
        f"near-bound folds (tau within {NEAR_BOUND} of a bound): {near})",
        f"measured: retained_features = {len(res.features)} "
        f"(design note 3c expects >= {settings.min_retained}, random_noise absent: "
        f"{'random_noise' not in res.features})",
        f"measured: oof_f1_secondary = {sec} (design note 3c: reported, no threshold)",
    ]


def write_oof_report(res: RunResult, lines: list[str], out: Path) -> None:
    """Write ``oof.md``: measured lines, per-fold τ and retained counts, consensus features.

    Args:
        res: Result of ``run_oof``.
        lines: The ``measured:`` lines from ``threshold_lines``.
        out: Destination file.
    """
    body = ["# Out-of-fold evaluation", "", "## Measured", ""]
    body += [f"- {line}" for line in lines]
    body += ["", "## Primary folds", ""]
    p = res.primary
    body += ["| fold | train rows | inner folds | tau | features kept | predicted positive |"]
    body += ["|---|---|---|---|---|---|"]
    folds = zip(p.train_rows, p.inner_folds, p.thresholds, p.selected, p.pred_share, strict=True)
    for k, (rows, inner, tau, cols, share) in enumerate(folds):
        body.append(f"| {k + 1} | {rows} | {inner} | {tau:.2f} | {len(cols)} | {share:.2f} |")
    body += ["", f"measured: block_rows = {list(p.block_rows)}"]
    body += ["", f"Pooled OOF threshold (final model): {res.tau:.2f}", ""]
    body += ["## Consensus features", ""] + [f"- {c}" for c in res.features]
    out.write_text("\n".join(body) + "\n", encoding="utf-8")


def run(data_dir: Path, out_dir: Path, settings: Settings) -> RunResult:
    """Execute the whole pipeline and write the reports into ``out_dir``.

    Args:
        data_dir: Directory holding the raw files.
        out_dir: Directory for ``oof.md`` and ``feature_importance.md``.
        settings: Seed, tables and splitter parameters.

    Returns:
        The OOF run result.
    """
    start = time.perf_counter()
    prep = prepare(data_dir, settings)
    res = run_oof(prep, settings)
    out_dir.mkdir(parents=True, exist_ok=True)
    lines = threshold_lines(res, settings)
    for line in lines:
        LOG.info(line)
    write_oof_report(res, lines, out_dir / "oof.md")
    groups = primary_groups(prep, settings)
    table = permutation_report(
        prep.x, prep.y, primary_splitter(settings), groups, res.features, settings
    )
    write_importance_report(table, out_dir / "feature_importance.md")
    LOG.info("measured: wall time = %.1f s", time.perf_counter() - start)
    return res


def main(argv: list[str] | None = None) -> int:
    """CLI entry point (``python -m project.pipeline --data <dir> --out <dir>``)."""
    settings = Settings()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=settings.data_dir)
    parser.add_argument("--out", type=Path, default=settings.reports_dir)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    run(args.data, args.out, settings)
    return 0


if __name__ == "__main__" and "ipykernel" not in sys.modules:  # skipped when inlined
    raise SystemExit(main())
