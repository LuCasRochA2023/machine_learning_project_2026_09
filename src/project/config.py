"""Single configuration object: seed, paths and the Design tables (contract C14, design notes 3a-3c)."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Project settings; every default works with no ``.env`` present.

    Environment variables prefixed ``REPEAT_`` (or a ``.env`` file) override the defaults.
    """

    model_config = SettingsConfigDict(env_file=".env", env_prefix="REPEAT_", extra="ignore")

    seed: int = 42
    data_dir: Path = Path("data/sample")
    raw_dir: Path = Path("data/raw")
    reports_dir: Path = Path("reports")
    submission_dir: Path = Path("reports/submissions")
    deliverables_dir: Path = Path("deliverables")
    idea_path: Path = Path("handin.yml")

    # design note 3a (docs/DESIGN.md): time-ordered primary splitter, GroupKFold secondary.
    embargo_days: int = 90
    n_blocks: int = 6
    # C8 swap rule, set from reports/clean_audit.md: a committed default, not an env value.
    inner_min_train: int = 30  # smallest embargoed train set an inner fold may use
    outer_min_train: int = 150  # validity rule: embargoed fold-train rows a validated fold needs
    inner_min_folds: int = 2  # validity rule: inner folds the fold-train must still yield
    primary_splitter: Literal["time", "group"] = "time"

    # design note 3b (docs/DESIGN.md): row-wise cleaning tables.
    sentinel_cap: float = 1e6
    sentinel_columns: tuple[str, ...] = ("prior_mean_purchase_value", "spend_365d")
    nonneg_columns: tuple[str, ...] = (
        "days_since_previous_purchase",
        "prior_mean_gap_days",
        "prior_mean_purchase_value",
        "spend_365d",
    )
    consistency_tolerance: float = 1.001  # R3: prior_* / spend_365d may exceed the total by 0.1 %
    first_buyer_columns: tuple[str, ...] = (  # R3 rule 3: structurally null when no prior purchase
        "prior_std_gap_days",
        "prior_mean_gap_days",
        "prior_std_purchase_value",
        "prior_mean_purchase_value",
        "days_since_previous_purchase",
        "prior_min_purchase_value",
        "prior_max_purchase_value",
    )
    identity_columns: tuple[str, ...] = ("customer_tenure_days",)
    identifier_columns: tuple[str, ...] = (
        "ID",
        "customer_id",
        "purchase_date",
        "random_noise",
        "document_series",
    )
    clientes_columns: tuple[str, ...] = ("country_or_region", "commercial_region", "island")
    min_frequency: float = 0.01

    # design note 3c (docs/DESIGN.md): selection and metric thresholds.
    spearman_cap: float = 0.95
    n_repeats: int = 10
    min_retained: int = 5
    baseline_f1: float = 0.7173
