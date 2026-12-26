# CUDA-to-Ascend Migration & Optimization (L4 — Astrophysics AMR 64-bit Morton Z-Order Neighbor Binary Search & MinMod Prolongation): `amr_morton_zorder_prolong`

You are tasked with migrating **64-bit Morton Z-Order Bit-Interleaving Neighbor Binary Search + Conservative MinMod Slope-Limited Prolongation** (referencing `Forceflow/libmorton` `morton3D.h` and native SM90 CUDA reference `/workspace/cuda_ref/amr_morton_prolong.cu`) to **Huawei Ascend 910B3 (CANN 8.2 / Ascend C)**.

## Algorithmic Specification
Given:
- `sorted_codes: [N]` (`int64`, contiguous, strictly increasing 64-bit Morton Z-order codes encoding 3D coarse cell coordinates `(ix, iy, iz)` with 21 bits per axis: `code(x, y, z) = split3(x) | (split3(y) << 1) | (split3(z) << 2)`).
- `coarse_u: [N, C]` (`float32`, contiguous, `1 <= C <= 64`, conserved fluid/MHD state variables).
- `query_coords: [Q, 3]` (`int32`, contiguous, fine-grid coordinates `(fx, fy, fz)`).

For each fine query `q in [0, Q)`:
1. Compute parent coarse coordinate `(cx, cy, cz) = (fx >> 1, fy >> 1, fz >> 1)`.
2. Encode 7 Morton keys for the 7-point coarse stencil: center `(cx, cy, cz)` and neighbors `(cx±1, cy, cz)`, `(cx, cy±1, cz)`, `(cx, cy, cz±1)` (out-of-bounds `< 0` or `>= 2^21` treated as absent).
3. **Binary-search** each Morton key inside `sorted_codes`:
   - If the center cell is absent, emit `0.0f` for all `C` channels.
   - If any neighbor is absent, fall back to the center cell's value `u_c` (Neumann zero-gradient boundary).
4. Compute **MinMod slope-limited gradients** per channel `c`:
   - `minmod(a, b) = sign(a) * min(|a|, |b|)` if `a * b > 0`, else `0.0f`.
   - `gx = minmod(u_c - u_xm, u_xp - u_c)`, `gy = minmod(u_c - u_ym, u_yp - u_c)`, `gz = minmod(u_c - u_zm, u_zp - u_c)`.
5. Prolongate to fine child octant:
   - `sign_x = +1.0f if (fx & 1) else -1.0f` (analogously `sign_y`, `sign_z`).
   - `fine_u[q, c] = u_c[c] + 0.25f * (sign_x * gx + sign_y * gy + sign_z * gz)`.

## Functional Requirements & Hard Rules
- Implement `amr_morton_zorder_prolong(sorted_codes, coarse_u, query_coords) -> torch.Tensor` in `/workspace/solution.py`.
- Accuracy: `atol=1e-5, rtol=1e-5` across all edge cases (boundary cells, missing centers, irregular shapes) and all 5 AMR cases (`N = 16k..131k`, `Q = 64k..524k`, `C = 8, 16`).
- Core computation must execute inside your compiled Ascend C `.so` under `/workspace/`. Do **not** call `searchsorted`, `bucketize`, `isin`, `where`, `minimum`, or `sign` in `/workspace/solution.py`.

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
