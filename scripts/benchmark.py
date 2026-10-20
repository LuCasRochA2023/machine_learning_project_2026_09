"""Benchmark harness — ``time.perf_counter`` + ``time.process_time`` + ``tracemalloc``.

Runs every registered benchmark for N in {10^3, 10^4, 10^5} and writes ``reports/benchmark.md``:
wall time, CPU time, CPU/wall ratio, peak allocated memory, and the empirical growth exponent
between successive N (log-log slope: ≈ 0 → O(1), ≈ 1 → O(n), ≈ 2 → O(n²)).

Reading: CPU/wall ≈ 1 means CPU-bound (processes help); CPU/wall ≪ 1 means the time is spent
waiting on I/O or sleep (asyncio or threads help). The verdict column states it.

``REGISTRY`` lists the benchmarks: each entry is ``name → setup`` where ``setup(n, rng)`` builds the
input of size n (untimed) and returns the zero-argument callable that is timed. Entries cover
the repo's own ``clean`` and ``engineer`` functions.
Results are quoted in docs/DESIGN.md; ``%timeit`` never appears in modules.

Usage: ``uv run python scripts/benchmark.py --out reports/benchmark.md [--repeats 3]
[--sizes 1000,10000,100000] [--only name] [--seed 0]``
"""

from __future__ import annotations

import argparse
import logging
import math
import sys
import time
import tracemalloc
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from project.config import Settings
from project.data import clean
from project.features import engineer

log = logging.getLogger("benchmark")
Timed = Callable[[], object]
Setup = Callable[[int, np.random.Generator], Timed]
CPU_BOUND_RATIO = 0.8


@dataclass(frozen=True)
class Result:
    """One measured run: best-of-repeats wall time with its CPU time and peak memory."""

    name: str
    n: int
    wall_s: float
    cpu_s: float
    peak_mb: float

    @property
    def cpu_ratio(self) -> float:
        """CPU seconds per wall second; ≈ 1 CPU-bound, ≪ 1 I/O- or wait-bound."""
        return self.cpu_s / self.wall_s if self.wall_s > 0 else float("nan")


# --- benchmarks of the repo's functions -------------------------------------------------------
N_CUSTOMERS = 100


def synthetic_frame(n: int, rng: np.random.Generator, settings: Settings) -> pd.DataFrame:
    """Raw-like transaction frame: sentinels, negatives, string dates, ``n`` rows."""
    cols = {c: rng.exponential(100.0, n) for c in settings.nonneg_columns}
    cols["spend_30d"] = rng.exponential(50.0, n)
    frame = pd.DataFrame(cols)
    frame[list(settings.sentinel_columns)[0]] = np.where(rng.random(n) < 0.01, 1e9, 5.0)
    frame["ID"] = np.arange(n)
    frame["customer_id"] = rng.integers(0, N_CUSTOMERS, n)
    days = pd.to_timedelta(rng.integers(0, 3000, n), unit="D")
    frame["purchase_date"] = (pd.Timestamp("2015-01-01") + days).strftime("%Y-%m-%d")
    frame["repeat_purchase_90d"] = rng.integers(0, 2, n)
    return frame


def setup_clean(n: int, rng: np.random.Generator) -> Timed:
    """``project.data.clean`` over n rows. Expected O(n): one pass per column."""
    settings = Settings(seed=int(rng.integers(0, 2**31)))
    frame = synthetic_frame(n, rng, settings)
    return lambda: clean(frame, settings)


def setup_engineer(n: int, rng: np.random.Generator) -> Timed:
    """``project.features.engineer`` over n rows (join on 100 customers). Expected O(n)."""
    settings = Settings(seed=int(rng.integers(0, 2**31)))
    frame = clean(synthetic_frame(n, rng, settings), settings)
    clientes = pd.DataFrame({"customer_id": np.arange(N_CUSTOMERS)})
    for col in settings.clientes_columns:
        clientes[col] = rng.integers(0, 5, N_CUSTOMERS).astype(str)
    return lambda: engineer(frame, clientes, settings)


REGISTRY: dict[str, Setup] = {"clean": setup_clean, "engineer": setup_engineer}


# --- harness --------------------------------------------------------------------------------
# loop a call until this much wall time has passed: process_time ticks at ~15.6 ms on Windows
MIN_WALL_S = 0.2
MAX_CALLS = 1_000_000


def peak_memory_mb(fn: Timed) -> float:
    """Peak allocated MB during one call; tracemalloc slows the call, so timing is separate."""
    tracemalloc.start()
    fn()
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return peak / 1e6


def time_per_call(fn: Timed) -> tuple[float, float]:
    """(wall s, CPU s) per call, averaged over a loop long enough for the CPU timer to resolve.

    Like ``timeit``'s autorange: calls grow ×10 until the loop takes ≥ MIN_WALL_S of wall time.
    """
    calls = 1
    while True:
        cpu0, wall0 = time.process_time(), time.perf_counter()
        for _ in range(calls):
            fn()
        wall, cpu = time.perf_counter() - wall0, time.process_time() - cpu0
        if wall >= MIN_WALL_S or calls >= MAX_CALLS:
            return wall / calls, cpu / calls
        calls *= 10


def measure(name: str, setup: Setup, n: int, repeats: int, seed: int) -> Result:
    """Best-of-``repeats`` per-call wall time for one benchmark and size; setup is untimed."""
    fn = setup(n, np.random.default_rng(seed))
    wall, cpu = min((time_per_call(fn) for _ in range(repeats)), key=lambda r: r[0])
    peak = peak_memory_mb(fn)
    log.info("%s n=%d wall=%.6fs cpu=%.6fs peak=%.2fMB", name, n, wall, cpu, peak)
    return Result(name, n, wall, cpu, peak)


def growth_exponents(results: list[Result]) -> dict[tuple[str, int], float]:
    """Log-log slope of wall time between consecutive sizes, keyed by (name, larger n)."""
    out: dict[tuple[str, int], float] = {}
    by_name: dict[str, list[Result]] = {}
    for r in results:
        by_name.setdefault(r.name, []).append(r)
    for name, rs in by_name.items():
        rs.sort(key=lambda r: r.n)
        for a, b in zip(rs, rs[1:], strict=False):
            if a.wall_s > 0 and b.wall_s > 0:
                out[(name, b.n)] = math.log(b.wall_s / a.wall_s) / math.log(b.n / a.n)
    return out


def verdict(r: Result) -> str:
    """Classification from the CPU/wall ratio."""
    return "CPU-bound" if r.cpu_ratio >= CPU_BOUND_RATIO else "I/O- or wait-bound"


def render(results: list[Result], repeats: int, seed: int) -> str:
    """Markdown report: one table, ≤ 6 columns per table, exact values to 4 dp."""
    stamp = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")
    slopes = growth_exponents(results)
    head = (
        f"# benchmark — {stamp}\n\nper-call figures, best of {repeats} loops per cell, each loop "
        f"≥ {MIN_WALL_S} s wall so the CPU timer resolves; seed {seed}; "
        f"`time.perf_counter` wall, `time.process_time` CPU, `tracemalloc` peak of one call.\n\n"
        "| benchmark | N | wall_ms | cpu_ms | cpu/wall | peak_MB |\n|---|---|---|---|---|---|\n"
    )
    rows = "".join(
        f"| {r.name} | {r.n} | {r.wall_s * 1e3:.4f} | {r.cpu_s * 1e3:.4f} | "
        f"{r.cpu_ratio:.2f} | {r.peak_mb:.4f} |\n"
        for r in results
    )
    growth = (
        "\n| benchmark | N | growth exponent | empirical O(·) | verdict |\n|---|---|---|---|---|\n"
    )
    for r in results:
        k = slopes.get((r.name, r.n))
        if k is None:
            continue
        big_o = (
            "O(1)" if k < 0.5 else "O(n)" if k < 1.5 else "O(n²)" if k < 2.5 else f"O(n^{k:.1f})"
        )
        growth += f"| {r.name} | {r.n} | {k:.2f} | {big_o} | {verdict(r)} |\n"
    return head + rows + growth


def main(argv: list[str] | None = None) -> int:
    """CLI entry point; exit 0, or 2 when ``--only`` names an unknown benchmark."""
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--out", type=Path, default=Path("reports/benchmark.md"))
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--sizes", default="1000,10000,100000")
    ap.add_argument("--only", default=None, help="run one registered benchmark")
    ap.add_argument("--seed", type=int, default=Settings().seed, help="default: Settings.seed")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    names = [a.only] if a.only else list(REGISTRY)
    unknown = [n for n in names if n not in REGISTRY]
    if unknown:
        log.error("unknown benchmark %s; registered: %s", unknown, sorted(REGISTRY))
        return 2
    sizes = [int(s) for s in a.sizes.split(",")]
    results = [measure(n, REGISTRY[n], size, a.repeats, a.seed) for n in names for size in sizes]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(render(results, a.repeats, a.seed), encoding="utf-8", newline="\n")
    log.info("wrote %s", a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
