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
    ) -> None:
        """Store the block count, embargo and the short-fold policy.

        ``skip_short=True`` (inner folds on small fold-train sets) drops a fold whose embargoed
        train set has fewer than ``min_train`` rows instead of raising; the primary splitter
        keeps the strict default so C8 always sees ``n_blocks - 1`` folds.

        Raises:
            ValueError: if ``n_blocks`` < 2 or ``embargo_days`` < 0.
        """
        if n_blocks < 2 or embargo_days < 0:
            raise ValueError("TimeBlockSplit needs n_blocks >= 2 and embargo_days >= 0")
        self.n_blocks = n_blocks
        self.embargo_days = embargo_days
        self.min_train = min_train
        self.skip_short = skip_short

    def get_n_splits(self, X: object = None, y: object = None, groups: object = None) -> int:  # noqa: N803
        """Return the number of folds ``split`` yields.

        ``n_blocks - 1`` (block 0 is never validated); with ``skip_short`` and ``groups`` given,
        the folds that survive the embargo, so sklearn searches see consistent counts.
        Complexity: O(n log n) when ``groups`` is given (one pass of ``split``).
        """
        if self.skip_short and groups is not None:
            return sum(1 for _ in self.split(X, y, groups=groups))
        return self.n_blocks - 1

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
        order = np.argsort(dates.to_numpy(), kind="stable")
        blocks = np.array_split(order, self.n_blocks)
        yielded = 0
        for k in range(1, self.n_blocks):
            valid = blocks[k]
            train = self._embargoed_train(dates, blocks, k)
            if len(train) >= max(self.min_train, 1):
                yielded += 1
                yield train, valid
            elif not self.skip_short:
                raise ValueError(f"TimeBlockSplit: embargo leaves fold {k} without training rows")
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
    """Return the primary splitter selected by ``settings.primary_splitter`` (C8 swap rule)."""
    if settings.primary_splitter == "group":
        return make_group_splitter(settings)
    return TimeBlockSplit(settings.n_blocks, settings.embargo_days)


def inner_splitter(outer: object, settings: Settings) -> TimeBlockSplit | GroupKFold:
    """Return the same splitter class as ``outer`` with ``INNER_FOLDS`` folds (nested τ, C12)."""
    if isinstance(outer, TimeBlockSplit):
        return inner_time_splitter(settings)
    return make_group_splitter(settings, INNER_FOLDS)


def inner_time_splitter(settings: Settings) -> TimeBlockSplit:
    """Time-ordered inner splitter that skips folds the embargo leaves too short (RFECV, τ)."""
    return TimeBlockSplit(
        INNER_FOLDS + 1, settings.embargo_days, settings.inner_min_train, skip_short=True
    )
