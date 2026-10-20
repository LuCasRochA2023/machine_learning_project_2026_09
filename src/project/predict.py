"""Fit the final model and write the Kaggle submission CSV (contract C13 (docs/DESIGN.md))."""

from __future__ import annotations

import argparse
import logging
import re
import shutil
import sys
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from project.algorithms import load_factory
from project.config import Settings
from project.data import ROW_KEY, TARGET
from project.model import EstimatorFactory, make_pipeline, with_aux
from project.pipeline import Prepared, RunResult, prepare, run_oof

LOG = logging.getLogger(__name__)


def submission_prefix(idea_path: Path) -> str:
    """Read ``submission_prefix`` from the hand-in settings file.

    Args:
        idea_path: Path to ``handin.yml``.

    Returns:
        The submission prefix string.

    Raises:
        KeyError: if the key is absent.
    """
    for line in idea_path.read_text(encoding="utf-8").splitlines():
        m = re.match(r"^submission_prefix:\s*(\S+)\s*$", line.strip())
        if m:
            return m.group(1)
    raise KeyError(f"submission_prefix not found in {idea_path}")


def next_submission_name(directory: Path, prefix: str) -> str:
    """Next free ``<prefix>NN.csv`` in ``directory`` (NN from 01), as scripts/deliver.py counts."""
    pattern = re.compile(rf"^{re.escape(prefix)}(\d+)\.csv$")
    used = [int(m.group(1)) for p in directory.glob("*.csv") if (m := pattern.match(p.name))]
    return f"{prefix}{(max(used) + 1 if used else 1):02d}.csv"


def label_test(
    prep: Prepared,
    features: Sequence[str],
    settings: Settings,
    factory: EstimatorFactory | None,
    tau: float,
) -> pd.DataFrame:
    """Fit on all cleaned train rows and label ``test`` at the cutoff ``tau``.

    Args:
        prep: Prepared train and test matrices.
        features: Consensus feature names.
        settings: Seed and tables.
        factory: Fresh-estimator factory; None = logistic regression.
        tau: Cutoff on the predicted probability (pooled out-of-fold).

    Returns:
        Frame with ``ID`` and ``repeat_purchase_90d`` (0/1), one row per test row.
    """
    feats = list(features)
    xtr, xte = with_aux(prep.x, feats), with_aux(prep.x_test, feats)
    model = make_pipeline(xtr, settings, factory() if factory else None, feats)
    model.fit(xtr, prep.y)
    proba = model.predict_proba(xte)[:, 1]
    return pd.DataFrame({ROW_KEY: prep.test_ids.to_numpy(), TARGET: (proba >= tau).astype(int)})


def _check_inputs(prep: Prepared, res: RunResult, data_dir: Path) -> None:
    """Raise ``ValueError`` on an empty feature set or when ``clean`` dropped a test row."""
    if not res.features:
        raise ValueError("predict: the consensus feature set is empty")
    if len(prep.test_ids) != len(pd.read_csv(data_dir / "test.csv", usecols=[ROW_KEY])):
        raise ValueError("predict: clean() dropped test rows; every ID must be predicted")


def predict_submission(
    data_dir: Path,
    out_dir: Path,
    settings: Settings,
    factory: EstimatorFactory | None = None,
) -> Path:
    """Fit on all cleaned train rows with the consensus features and write the next CSV.

    The consensus features and the pooled-OOF threshold come from the primary OOF run
    (selection and τ never saw the test file). Complexity: dominated by ``run_oof``.

    Args:
        data_dir: Directory with the four CSVs.
        out_dir: Directory to write ``<submission_prefix>NN.csv`` into (created).
        settings: Seed, tables and the settings path.
        factory: Fresh-estimator factory for the final model and its τ; None = logistic regression.

    Returns:
        Path of the written file.

    Raises:
        ValueError: if no feature survives selection or ``clean`` dropped a test row.
    """
    prep = prepare(data_dir, settings)
    res = run_oof(prep, settings, with_secondary=False, factory=factory)
    _check_inputs(prep, res, data_dir)
    frame = label_test(prep, res.features, settings, factory, res.tau)
    labels = frame[TARGET]
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / next_submission_name(out_dir, submission_prefix(settings.idea_path))
    frame.to_csv(path, index=False)
    LOG.info(
        "predict: %s (tau %.2f, %d features, positive share %.3f)",
        path.name,
        res.tau,
        len(res.features),
        labels.mean(),
    )
    return path


def main(argv: list[str] | None = None) -> int:
    """CLI: write into the submission registry, then copy to ``--out`` (``make predict``)."""
    settings = Settings()
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("--idea", type=Path, default=settings.idea_path)
    parser.add_argument("--out", type=Path, default=settings.deliverables_dir)
    parser.add_argument("--data", type=Path, default=settings.raw_dir)
    parser.add_argument("--model", type=Path, default=None, help="models.json from algorithms")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    settings = settings.model_copy(update={"idea_path": args.idea})
    factory = load_factory(args.model, settings) if args.model else None
    path = predict_submission(args.data, settings.submission_dir, settings, factory)
    args.out.mkdir(parents=True, exist_ok=True)
    shutil.copy2(path, args.out / path.name)
    return 0


if __name__ == "__main__" and "ipykernel" not in sys.modules:  # skipped when inlined
    raise SystemExit(main())
