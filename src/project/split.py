"""Cross-validation splitters (contract C8 (docs/DESIGN.md), design note 3a (docs/DESIGN.md)).

``TimeBlockSplit`` is the primary splitter: rows sorted by date, contiguous blocks, expanding
window, and an embargo that drops fold-train rows too close to the validation block.
``GroupKFold`` on ``customer_id`` is the secondary, customer-disjoint splitter.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from project.config import Settings

LOG = logging.getLogger(__name__)
GROUP_FOLDS = 5
INNER_FOLDS = 3


def date_blocks(dates: pd.Series | np.ndarray, n_blocks: int) -> list[np.ndarray]:
    """Cut ``n_blocks`` contiguous blocks over the sorted unique dates (C8).

    The unique dates are split with ``np.array_split``; a block's rows are the rows dated
    inside it, so no date sits in two blocks. Complexity: O(n log n).

    Args:
        dates: Row dates, positional.
        n_blocks: Number of blocks.

    Returns:
        One array of row positions per block, in date order (stable within a date).
    """
    values = pd.to_datetime(pd.Series(np.asarray(dates))).to_numpy()
    unique, inverse = np.unique(values, return_inverse=True)
    block_of_date = np.empty(len(unique), dtype=int)
    for b, part in enumerate(np.array_split(np.arange(len(unique)), n_blocks)):
        block_of_date[part] = b
    order = np.argsort(inverse, kind="stable")
    row_block = block_of_date[inverse][order]
    return [order[row_block == b] for b in range(n_blocks)]


class TimeBlockSplit:
    """Expanding-window splitter over contiguous date blocks with a label-horizon embargo.

    Fold ``k`` (k = 1 .. n_blocks - 1) trains on blocks ``0 .. k - 1`` minus every row dated
    within ``embargo_days`` of the first validation date, and validates on block ``k``, so that
    ``max(train date) + embargo_days < min(valid date)`` holds strictly. Follows the sklearn
    splitter protocol; the dates arrive through ``groups``.

    Complexity: O(n log n) per ``split`` call (one sort), O(n) per fold.
    """

    def __init__(
        self,
        n_blocks: int = 6,
        embargo_days: int = 90,
        min_train: int = 1,
        skip_short: bool = False,
        inner: TimeBlockSplit | None = None,
        min_inner_folds: int = 0,
    ) -> None:
        """Store the block count, embargo, the short-fold policy and the outer gate.

        ``skip_short=True`` drops a fold whose embargoed train set has fewer than ``min_train``
        rows instead of raising. With ``inner`` set (the outer gate, C8), a fold is also dropped
        unless ``inner`` yields at least ``min_inner_folds`` folds on its train dates.

        Raises:
            ValueError: if ``n_blocks`` < 2 or ``embargo_days`` < 0.
        """
        if n_blocks < 2 or embargo_days < 0:
            raise ValueError("TimeBlockSplit needs n_blocks >= 2 and embargo_days >= 0")
        self.n_blocks = n_blocks
        self.embargo_days = embargo_days
        self.min_train = min_train
        self.skip_short = skip_short
        self.inner = inner
        self.min_inner_folds = min_inner_folds

    def get_n_splits(self, X: object = None, y: object = None, groups: object = None) -> int:  # noqa: N803
        """Return the number of folds ``split`` yields.

        Without ``groups``: ``n_blocks - 1`` (block 0 is never validated). With ``groups``: the
        folds that survive the embargo and the outer gate, so searches see consistent counts.
        Never raises for a split that yields nothing (the count is 0); ``split`` itself does.
        Complexity: O(n log n) when ``groups`` is given.
        """
        if groups is None:
            return self.n_blocks - 1
        dates = pd.to_datetime(pd.Series(np.asarray(groups)))
        if dates.isna().any():
            raise ValueError("TimeBlockSplit: NaT in dates; run clean() first")
        blocks = date_blocks(dates, self.n_blocks)
        trains = (self._embargoed_train(dates, blocks, k) for k in range(1, self.n_blocks))
        return sum(1 for train in trains if self._gate_passes(dates, train))

    def _gate_passes(self, dates: pd.Series, train: np.ndarray) -> bool:
        """True when the embargoed train set has enough rows and enough inner folds."""
        if len(train) < max(self.min_train, 1):
            return False
        if self.inner is None:
            return True
        n_inner = self.inner.get_n_splits(groups=dates.iloc[train].to_numpy())
        return n_inner >= self.min_inner_folds

    def _embargoed_train(self, dates: pd.Series, blocks: list[np.ndarray], k: int) -> np.ndarray:
        """Positions in blocks ``0 .. k - 1`` dated before ``min(valid date) - embargo_days``."""
        limit = dates.iloc[blocks[k]].min() - pd.Timedelta(days=self.embargo_days)
        past = np.concatenate(blocks[:k])
        return past[(dates.iloc[past] < limit).to_numpy()]

    def split(
        self,
        X: object,  # noqa: N803
        y: object = None,
        groups: pd.Series | np.ndarray | None = None,
    ) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        """Yield ``(train_positions, valid_positions)`` per fold.

        Args:
            X: Ignored except for its length check.
            y: Ignored.
            groups: Row dates (datetime-like), positional with ``X``.

        Yields:
            Integer position arrays, train in date order.

        Raises:
            ValueError: if dates are missing, contain NaT, or the embargo empties a train set.
        """
        if groups is None:
            raise ValueError("TimeBlockSplit needs the row dates through `groups`")
        dates = pd.to_datetime(pd.Series(np.asarray(groups)))
        if dates.isna().any():
            raise ValueError("TimeBlockSplit: NaT in dates; run clean() first")
        blocks = date_blocks(dates, self.n_blocks)
        yielded = 0
        for k in range(1, self.n_blocks):
            valid = blocks[k]
            train = self._embargoed_train(dates, blocks, k)
            if self._gate_passes(dates, train):
                yielded += 1
                yield train, valid
            elif not self.skip_short:
                raise ValueError(f"TimeBlockSplit: embargo leaves fold {k} without training rows")
            else:
                LOG.info("TimeBlockSplit: fold %d skipped (%d train rows)", k, len(train))
        if yielded == 0:
            raise ValueError("TimeBlockSplit: no fold has enough training rows after the embargo")


def make_group_splitter(settings: Settings, n_splits: int = GROUP_FOLDS) -> GroupKFold:
    """Return the customer-disjoint splitter: shuffled GroupKFold seeded with ``settings.seed``.

    Args:
        settings: Provides the seed.
        n_splits: Number of customer-disjoint folds.

    Returns:
        A shuffled ``GroupKFold`` with ``n_splits`` folds.
    """
    return GroupKFold(n_splits=n_splits, shuffle=True, random_state=settings.seed)


def primary_splitter(settings: Settings) -> TimeBlockSplit | GroupKFold:
    """Return the primary splitter selected by ``settings.primary_splitter`` (C8 swap rule).

    The time splitter carries the outer gate: a fold validates only with ``outer_min_train``
    embargoed train rows and ``inner_min_folds`` inner folds, else it is logged and skipped.

    Args:
        settings: Splitter choice, block count, embargo, minimum sizes and seed.

    Returns:
        A ``TimeBlockSplit`` or, for the group swap, a shuffled ``GroupKFold``.
    """
    if settings.primary_splitter == "group":
        return make_group_splitter(settings)
    return TimeBlockSplit(
        settings.n_blocks,
        settings.embargo_days,
        settings.outer_min_train,
        skip_short=True,
        inner=inner_time_splitter(settings),
        min_inner_folds=settings.inner_min_folds,
    )


def inner_splitter(outer: object, settings: Settings) -> TimeBlockSplit | GroupKFold:
    """Return the same splitter class as ``outer`` with ``INNER_FOLDS`` folds (nested τ, C12).

    Args:
        outer: The outer splitter.
        settings: Embargo, minimum sizes and seed.

    Returns:
        An inner splitter of the same class as ``outer``.
    """
    if isinstance(outer, TimeBlockSplit):
        return inner_time_splitter(settings)
    return make_group_splitter(settings, INNER_FOLDS)


def inner_time_splitter(settings: Settings) -> TimeBlockSplit:
    """Time-ordered inner splitter that skips folds the embargo leaves too short (RFECV, τ).

    Args:
        settings: Embargo and inner minimum train size.

    Returns:
        A ``TimeBlockSplit`` with ``INNER_FOLDS`` usable folds at most.
    """
    return TimeBlockSplit(
        INNER_FOLDS + 1, settings.embargo_days, settings.inner_min_train, skip_short=True
    )
