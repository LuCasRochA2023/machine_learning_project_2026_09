# benchmark — 2026-10-17 15:44 UTC

per-call figures, best of 3 loops per cell, each loop ≥ 0.2 s wall so the CPU timer resolves; seed 42; `time.perf_counter` wall, `time.process_time` CPU, `tracemalloc` peak of one call.

| benchmark | N | wall_ms | cpu_ms | cpu/wall | peak_MB |
|---|---|---|---|---|---|
| clean | 1000 | 3.2818 | 3.2812 | 1.00 | 0.1747 |
| clean | 10000 | 5.5389 | 5.6250 | 1.02 | 1.6149 |
| clean | 100000 | 34.2027 | 32.8125 | 0.96 | 16.0148 |
| engineer | 1000 | 2.2517 | 2.3438 | 1.04 | 0.0686 |
| engineer | 10000 | 2.8349 | 2.8125 | 0.99 | 0.5726 |
| engineer | 100000 | 19.1335 | 19.2188 | 1.00 | 5.6125 |

| benchmark | N | growth exponent | empirical O(·) | verdict |
|---|---|---|---|---|
| clean | 10000 | 0.23 | O(1) | CPU-bound |
| clean | 100000 | 0.79 | O(n) | CPU-bound |
| engineer | 10000 | 0.10 | O(1) | CPU-bound |
| engineer | 100000 | 0.83 | O(n) | CPU-bound |
