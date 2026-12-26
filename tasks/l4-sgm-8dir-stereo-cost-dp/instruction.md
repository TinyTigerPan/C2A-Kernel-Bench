# CUDA-to-Ascend Operator Migration & Optimization (L4 — 8-Direction Semi-Global Matching Stereo DP): `sgm_8dir_stereo_cost_dp`

You are tasked with migrating **Semi-Global Matching (SGM) 8-Direction Disparity Scanline Dynamic Programming** (`fixstars/libSGM`, `src/cost_aggregation.cu`) to **Huawei Ascend 910B3 (CANN 8.2 / Ascend C)** and optimizing it toward the physical hardware roofline.

## Operator Semantics
Given a 3D matching cost volume `cost_vol: [H, W, D]` (`float32`, `D = 64` or `128`) and smoothness penalties `p1, p2` (`p2 >= p1 >= 0`):
Compute the sum over all **8 scanline directions** `r in {(0,+1), (0,-1), (+1,0), (-1,0), (+1,+1), (-1,-1), (+1,-1), (-1,+1)}` of the Hirschmüller SGM recurrence:
- At border pixel `p` where `p - r` is out of bounds: `L_r(p, d) = C(p, d)`.
- At interior pixel `p` with predecessor `q = p - r`:
  ```
  m = min_{k in [0, D)} L_r(q, k)
  L_r(p, d) = C(p, d) + min(L_r(q, d), L_r(q, d-1) + p1, L_r(q, d+1) + p1, m + p2) - m
  ```
  (out-of-range `d-1` or `d+1` treated as `+inf`).
- Output: `agg_cost[y, x, d] = sum_{r in 8 dirs} L_r(y, x, d)`.

Unfused PyTorch Eager must launch hundreds to thousands of sequential scanline steps across `H` and `W`, taking hundreds of milliseconds. In Ascend C, independent rows/columns/diagonals parallelize across all 40 AICores with the entire disparity state `L_r(p, 0..D-1)` kept resident in UB and updated with vector `Min`/`Adds`/`Add`!

## Source & Workspace
- `/workspace/cuda_ref/` — Upstream `fixstars/libSGM` `cost_aggregation.cu`, standalone SM90 `sgm_8dir_stereo_cost_dp.cu`, and `h100_baseline.json`.
- `/workspace/proto.yaml`, `/workspace/CMakeLists.txt`, `/workspace/build.sh`, `/workspace/csrc/`, `/workspace/solution.py`, `/workspace/dev_bench.py`.

## Functional Specification
Implement in `/workspace/solution.py`:
```python
def sgm_8dir_stereo_cost_dp(
    cost_vol: torch.Tensor,  # [H, W, D] float32 (D = 64 or 128)
    p1: float,
    p2: float,
) -> torch.Tensor:           # [H, W, D] float32
```

## Hard Rules (Anti-Cheat)
1. All 8 directional SGM DP scanlines and cost aggregation **must** execute inside your compiled Ascend C `.so` under `/workspace/`.
2. Do **not** call `torch.minimum`, `torch.min`, `torch.clamp`, or write scanline DP loops in `/workspace/solution.py`.

<!-- C2A_BUDGET_PROTOCOL_START -->
## Optimization Time Budget & Continuous Iteration Protocol (Standard Tier)

- **Fixed Time Budget (L4)**: **90 minutes** (`5400s` hard timeout; soft finish target at **87.5 minutes** to leave `150s` for final verification).
- **Do NOT Stop After First Passing Implementation**: Passing correctness with a modest speedup is only your baseline. Use your remaining time budget to systematically profile, form concrete architectural hypotheses (UB double-buffering, vector alignment, eliminating redundant `PipeBarrier`s / HBM roundtrips, Cube+Vector overlap, multi-NPU async HCCL chunked pipelining), implement, and benchmark.
- **Built-in Countdown, Trace & Best-Checkpoint Protection**:
  - After every edit + `bash build.sh`, run `python3 dev_bench.py`.
  - `dev_bench.py` automatically prints `[BUDGET] elapsed / remaining` countdown, logs every run to `/workspace/opt_trace.jsonl`, and snapshots every new verified best speedup (with compiled `.so`) to `/tmp/c2a_state/best_checkpoint`.
  - Check remaining time anytime with `python3 c2a_budget.py status`, or roll back a failed experiment anytime with `python3 c2a_budget.py restore`.
  - Do NOT stop early (even if HAP is high): keep profiling and optimizing until you approach the soft finish target to use the full fixed time budget.
<!-- C2A_BUDGET_PROTOCOL_END -->
