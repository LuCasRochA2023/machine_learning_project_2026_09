"""Draw the pipeline schematic for the 2-page handout (`reports/figures/pipeline.png`).

Run: ``uv run python scripts/pipeline_figure.py --out reports/figures/pipeline.png``
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

LOG = logging.getLogger("pipeline_figure")
STAGES = [
    ("1 Load", "train, test, clientes\npandera schemas"),
    (
        "2 Clean (row-wise)",
        "dates parsed; 10^9 sentinels\nand negatives -> NaN;\nall-null rows dropped",
    ),
    ("3 Engineer", "month, weekday;\nleft join 3 clientes cols;\nidentifiers dropped"),
    (
        "4 Select (fold-train)",
        "Spearman + MI filter,\nRFECV on inner time folds;\nnoise controls rejected",
    ),
    ("5 Preprocess (fold-train)", "median+indicator, log1p,\nscale; rare-level one-hot"),
    ("6 Model + tau", "L2 logistic regression;\ntau tuned on inner OOF"),
    ("7 Assess", "time blocks + 90 d embargo;\nGroupKFold check;\npooled OOF F1 vs 2p/(1+p)"),
    ("8 Predict", "refit on all train;\npooled tau; ID unchanged\n-> Kaggle CSV"),
]
COLUMNS = 4


def draw(out: Path) -> Path:
    """Render the eight stages in two rows and save a PNG at ``out``."""
    fig, ax = plt.subplots(figsize=(11, 4.6))
    ax.set_xlim(0, COLUMNS)
    ax.set_ylim(0, 2)
    ax.axis("off")
    for i, (title, body) in enumerate(STAGES):
        row, col = divmod(i, COLUMNS)
        x, y = col + 0.06, 1 - row + 0.08
        fitted = i in (3, 4, 5)
        box = FancyBboxPatch(
            (x, y),
            0.88,
            0.8,
            boxstyle="round,pad=0.02",
            fc="#e8f1fb" if fitted else "#f4f4f4",
            ec="#2b5c8a" if fitted else "#666666",
        )
        ax.add_patch(box)
        ax.text(x + 0.44, y + 0.62, title, ha="center", va="center", fontsize=10, weight="bold")
        ax.text(x + 0.44, y + 0.3, body, ha="center", va="center", fontsize=8.5)
        if col < COLUMNS - 1:
            ax.annotate("", (x + 1.0, y + 0.4), (x + 0.9, y + 0.4), arrowprops={"arrowstyle": "->"})
    ax.annotate("", (0.5, 0.88), (3.5, 1.08), arrowprops={"arrowstyle": "->", "ls": ":"})
    ax.text(
        2.0,
        -0.02,
        "Blue stages are fitted on training folds only; nothing is fitted on test.csv.",
        ha="center",
        fontsize=8.5,
        style="italic",
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=170, bbox_inches="tight")
    plt.close(fig)
    return out


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("reports/figures/pipeline.png"))
    args = parser.parse_args(argv)
    LOG.info("wrote %s", draw(args.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
