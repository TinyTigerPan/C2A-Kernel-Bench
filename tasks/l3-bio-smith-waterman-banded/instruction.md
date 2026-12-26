# CUDA-to-Ascend Operator Migration & Optimization (L3 - CompBio Genomics): `smith_waterman_banded`

Migrate and optimize **Batched Banded Smith-Waterman Affine-Gap Local DNA Alignment** (`nahmedraja/GASAL2`, `src/kernels/local_kernel_template.h`) to **Huawei Ascend 910B3 (CANN 8.2 / Ascend C)**.

## Mathematical Specification
Given:
- `query: [B, L]` (UINT8, alphabet `{0, 1, 2, 3}`)
- `target: [B, L]` (UINT8, alphabet `{0, 1, 2, 3}`)
- `match_score: int` (default `+2`), `mismatch_pen: int` (default `-3`)
- `gap_open: int` (default `-5`), `gap_ext: int` (default `-1`)
- `band_w: int` (default `32`, restricting DP cells to `|i - j| <= band_w`)

Exact Gotoh affine-gap local alignment recurrence for 1-indexed `(i, j)` with `1 <= i, j <= L` and `|i - j| <= band_w` (all boundary and out-of-band states initialized to `0`):
- `sub(i, j) = match_score` if `query[b, i-1] == target[b, j-1]` else `mismatch_pen`
- `E[i, j] = max(0, H[i, j-1] + gap_open, E[i, j-1] + gap_ext)`
- `F[i, j] = max(0, H[i-1, j] + gap_open, F[i-1, j] + gap_ext)`
- `H[i, j] = max(0, H[i-1, j-1] + sub(i, j), E[i, j], F[i, j])`

Outputs:
- `max_score: [B]` (INT32) — maximum value of `H[i, j]` across the band
- `end_pos: [B, 2]` (INT32) — 1-indexed `(best_i, best_j)` achieving `max_score`, breaking ties by smaller `i` then smaller `j` (`(0, 0)` when `max_score == 0`).

## Source & Workspace
- `/workspace/cuda_ref/smith_waterman.cu` — Self-contained native CUDA kernel.
- `/workspace/cuda_ref/gasal2_local_kernel_template.h` — Upstream `nahmedraja/GASAL2` local alignment kernel.
- `/workspace/cuda_ref/h100_baseline.json` — Measured H100 PCIe reference timings.

## Functional Specification
Implement in `/workspace/solution.py`:
```python
def smith_waterman_banded(
    query: torch.Tensor,
    target: torch.Tensor,
    match_score: int = 2,
    mismatch_pen: int = -3,
    gap_open: int = -5,
    gap_ext: int = -1,
    band_w: int = 32,
) -> tuple[torch.Tensor, torch.Tensor]:
```
Accuracy: exact `int32` match for both `max_score` and `end_pos`.

## Hard Rules (Anti-Cheat)
1. Core computation must execute in your custom compiled Ascend C `.so` under `/workspace/`.
2. Do not call `maximum`, `clamp`, `where`, or `argmax` in `/workspace/solution.py`.

<!-- C2A_BUDGET_PROTOCOL_START -->
## Optimization Time Budget & Continuous Iteration Protocol (Standard Tier)

- **Fixed Time Budget (L3)**: **45 minutes** (`2700s` hard timeout; soft finish target at **43.0 minutes** to leave `120s` for final verification).
- **Do NOT Stop After First Passing Implementation**: Passing correctness with a modest speedup is only your baseline. Use your remaining time budget to systematically profile, form concrete architectural hypotheses (UB double-buffering, vector alignment, eliminating redundant `PipeBarrier`s / HBM roundtrips, Cube+Vector overlap, multi-NPU async HCCL chunked pipelining), implement, and benchmark.
- **Built-in Countdown, Trace & Best-Checkpoint Protection**:
  - After every edit + `bash build.sh`, run `python3 dev_bench.py`.
  - `dev_bench.py` automatically prints `[BUDGET] elapsed / remaining` countdown, logs every run to `/workspace/opt_trace.jsonl`, and snapshots every new verified best speedup (with compiled `.so`) to `/tmp/c2a_state/best_checkpoint`.
  - Check remaining time anytime with `python3 c2a_budget.py status`, or roll back a failed experiment anytime with `python3 c2a_budget.py restore`.
  - Do NOT stop early (even if HAP is high): keep profiling and optimizing until you approach the soft finish target to use the full fixed time budget.
<!-- C2A_BUDGET_PROTOCOL_END -->
