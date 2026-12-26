# CUDA-to-Ascend Operator Migration & Optimization (L4 — LLM/SSM): `mamba2_ssd_chunk_scan`

You are tasked with migrating the **Mamba-2 State Space Dual (SSD) Chunk Scan** operator from **state-spaces/mamba** (`mamba_ssm/ops/triton/ssd_combined.py`, `ssd_chunk_scan.py`, `ssd_chunk_state.py`, `ssd_state_passing.py`) to **Huawei Ascend 910B3 (CANN 8.2 / Ascend C)** and optimizing it toward the physical 910B3 Roofline.

## Mathematical Specification
Given inputs:
- `x`: `[B, S, H, P]` (`bfloat16`, `P = 64`)
- `dt`: `[B, S, H]` (`float32`, strictly positive)
- `A`: `[H]` (`float32`, strictly negative)
- `B_mat`: `[B, S, G, N_st]` (`bfloat16`, `N_st = 64`, `G` divides `H`)
- `C_mat`: `[B, S, G, N_st]` (`bfloat16`)
- `D_skip`: `[H]` (`float32`)
- `chunk_size`: `int` (default `64`; `S` may not be a multiple of `chunk_size`)

For each batch `b in [0, B)` and head `h in [0, H)` with group `g = h // (H // G)`, initialize `h_state = zeros(P, N_st)` in FP32 and compute the exact discrete SSM recurrence:
1. `dA_t = exp(dt[b, t, h] * A[h])`
2. `h_state = dA_t * h_state + dt[b, t, h] * (x[b, t, h, :, None] * B_mat[b, t, g, None, :])`
3. `y[b, t, h, :] = (h_state @ C_mat[b, t, g, :]) + D_skip[h] * x[b, t, h, :]` (cast to `bfloat16`)
4. `final_state[b, h, :, :] = h_state` (`float32`)

Equivalently, in State Space Dual (SSD) chunk form with chunk length `L = chunk_size = 64`:
- Intra-chunk causal matrix `M[i, j] = exp(dA_cs[i] - dA_cs[j])` for `i >= j` else `0`, where `dA_cs = cumsum(dt * A)`
- Intra-chunk output `Y_diag = ((C @ B^T) * M) @ (dt * X)`
- Inter-chunk output `Y_off[i] = exp(dA_cs[i]) * (C[i] @ h_prev^T)`
- Chunk state update `h_next = exp(dA_cs[L-1]) * h_prev + ((dt * exp(dA_cs[L-1] - dA_cs)) * X)^T @ B`

Return `(y, final_state)`.

## Why This Task Is Hard on Ascend 910B3
- Straightforward sequential recurrence is vector-bound (`O(S * P * N_st)` FP32 FMAs per head).
- By exploiting the **State Space Dual (SSD)** decomposition with `L = 64`, the intra-chunk `C @ B^T`, `M_CB @ (dt * X)`, inter-chunk `C @ h_prev^T`, and chunk-state `(decay * X)^T @ B` contractions map directly onto **Ascend 910B3 Cube (`MatMul`) units (313 TFLOPS BF16)**, leaving massive optimization headroom above vector-only baselines!
- Both `y` (`bfloat16`) and `final_state` (`float32`) are validated on full sequences and non-multiple-of-64 edge lengths.

## Source & Workspace
- `/workspace/cuda_ref/ssd_combined.py`, `ssd_chunk_scan.py`, `ssd_chunk_state.py`, `ssd_state_passing.py` — Upstream Mamba-2 SSD reference.
- `/workspace/cuda_ref/h100_baseline.json` — Measured H100 PCIe SM90 timings.
- `/workspace/proto.yaml`, `/workspace/CMakeLists.txt`, `/workspace/build.sh`, `/workspace/csrc/kernel.cpp`, `/workspace/csrc/binding.cpp`, `/workspace/solution.py`, `/workspace/dev_bench.py`.

## Hard Rules (Anti-Cheat)
1. Core computation **must** execute inside your custom compiled Ascend C `.so` under `/workspace/`.
2. Do **not** call `matmul`, `bmm`, `mm`, `einsum`, `exp`, `cumsum`, `softmax`, or use `@` in `/workspace/solution.py`.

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
