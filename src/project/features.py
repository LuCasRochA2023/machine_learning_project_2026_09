"""Row-wise feature engineering and the model matrix (contract C5 (docs/DESIGN.md)-C7).

Every engineered value is a function of the row itself plus the clientes join, so recomputing on
a date-truncated frame gives identical values for the retained rows (C6).
"""

from __future__ import annotations

import logging

import pandas as pd

from project.config import Settings
from project.data import DATE, GROUP, TARGET

LOG = logging.getLogger(__name__)
DERIVED = ("month", "weekday")
CONTROL = "random_noise"
MISSING = "missing"


def engineer(frame: pd.DataFrame, clientes: pd.DataFrame, settings: Settings) -> pd.DataFrame:
    """Add ``month`` and ``weekday`` and left-join the admitted clientes columns.

    Pure: the caller's frames are not mutated; index and row order are preserved. The join key
    is unique in clientes (C1), so the row count cannot change (C7). Complexity: O(n).

    Args:
        frame: Output of ``clean`` (``purchase_date`` already datetime64).
        clientes: Validated clientes frame.
        settings: Provides ``clientes_columns``.

    Returns:
        A new frame with the extra columns.

    Raises:
        ValueError: if the join changed the row count.
    """
    admitted = clientes[[GROUP, *settings.clientes_columns]].set_index(GROUP)
    out = frame.join(admitted, on=GROUP, how="left")
    out["month"] = out[DATE].dt.month
    out["weekday"] = out[DATE].dt.weekday
    if len(out) != len(frame):
        raise ValueError(f"engineer: join changed the row count ({len(frame)} -> {len(out)})")
    return out


def _as_label(series: pd.Series) -> pd.Series:
    """Render a numeric or text column as object labels, NaN -> ``MISSING`` (nominal handling)."""
    if pd.api.types.is_numeric_dtype(series):
        series = series.astype("Int64")
    return series.astype("string").fillna(MISSING).astype(object)


def build_matrix(
    frame: pd.DataFrame, settings: Settings, controls: bool = False
) -> tuple[pd.DataFrame, pd.Series | None]:
    """Split an engineered frame into predictors and target.

    Drops ``identifier_columns`` and the target; ``controls=True`` keeps ``random_noise`` for the
    C10 shadow test. Nominal columns (text, ``month``, ``weekday``) become object labels with a
    ``"missing"`` level so no NaN reaches the encoder. Complexity: O(n).

    Args:
        frame: Output of ``engineer``.
        settings: Provides ``identifier_columns``.
        controls: Keep ``random_noise`` in the matrix.

    Returns:
        ``(X, y)``; ``y`` is None when the frame has no target column.
    """
    drop = set(settings.identifier_columns) - ({CONTROL} if controls else set())
    x = frame.drop(columns=[c for c in [*drop, TARGET] if c in frame.columns])
    nominal = [c for c in x.columns if not pd.api.types.is_numeric_dtype(x[c])]
    nominal += [c for c in DERIVED if c in x.columns]
    x = x.assign(**{c: _as_label(x[c]) for c in dict.fromkeys(nominal)})
    y = frame[TARGET].astype(int) if TARGET in frame.columns else None
    return x, y
