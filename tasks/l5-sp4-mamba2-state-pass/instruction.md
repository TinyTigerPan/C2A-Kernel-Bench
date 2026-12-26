# CUDA-to-Ascend Operator Migration & Optimization (L5 — 4-NPU Sequence-Parallel Mamba-2 SSM State Prefix Scan & Boundary Correction): `sp4_mamba2_state_pass`

You are tasked with migrating and optimizing a **4-NPU Sequence-Parallel (`SP=4`) Mamba-2 Structured State Space (SSD) State Prefix Scan & Local Chunk Boundary Correction** operator inspired by **Mamba-2** (`state-spaces/mamba`, `ssd_state_passing.py`) onto a **4x Huawei Ascend 910B3 full-mesh HCCS** node (CANN 8.2 / Ascend C / HCCL).

## Hardware Environment (4x Ascend 910B3 HCCS)
Inside this container, **4 physical Ascend 910B3 NPUs** (full-mesh HCCS interconnected, 1.6 TB/s HBM / 196 GB/s HCCS per NPU) are mounted as logical devices `npu:0..3`.
Your operator runs across all **`world_size = 4` ranks** in parallel (`torch.multiprocessing.spawn` with `hccl`).

## Mathematical Specification
A long sequence of length `4 * S_loc` is partitioned into 4 contiguous chunks across ranks `r in {0, 1, 2, 3}`. Each rank has already computed its zero-initial-state local SSM output `y_local` and final chunk state `chunk_state_local`.

On each rank `r`:
- `y_local`: `[B, S_loc, H, P]` FP32, contiguous (`H = 16, P = 64`).
- `C_local`: `[B, S_loc, H, N_st]` FP32, contiguous (`N_st = 64`).
- `dA_cumsum_local`: `[B, S_loc, H]` FP32, contiguous (cumulative log-decay from start of rank `r`'s chunk, `<= 0`).
- `chunk_state_local`: `[B, H, P, N_st]` FP32, contiguous (rank `r`'s zero-initial-state final 2D state).
- `chunk_decay_local`: `[B, H]` FP32, contiguous (`exp(total_log_decay_r) in (0, 1]`).

Compute on each rank `r`:
1. **Exact Sequential Prefix State Scan across the 4 ranks**:
   - `h_init[0] = 0`
   - `h_init[r] = chunk_decay[r-1] * h_init[r-1] + chunk_state[r-1]` for `r = 1..3`
   - `final_state_global[r] = chunk_decay[r] * h_init[r] + chunk_state[r]`
2. **Exact Local Chunk Boundary Correction** for every `(b, t, h, p)`:
   `y_global[b, t, h, p] = y_local[b, t, h, p] + exp(dA_cumsum_local[b, t, h]) * sum_{n=0}^{N_st-1} h_init[r][b, h, p, n] * C_local[b, t, h, n]`.
3. Return `(y_global, final_state_global)` on each rank `r`.

## Why This Task Is Hard (L5 Distributed SSM Co-Design)
The naive PyTorch Eager baseline performs two separate `all_gather_into_tensor` calls, runs a sequential Python loop over ranks, invokes `torch.einsum("bhpn,bthn->bthp", ...)` (materializing full `[B, S_loc, H, P]` intermediate HBM tensors), computes `torch.exp(dA_cumsum_local)`, multiplies, and adds in separate kernels.
To beat Eager and approach the 4-NPU Roofline (`HAP %`):
- **UB-Resident `[P, N_st]` State (`64x64 = 16 KB`)**: hold `h_init[b, h]` persistently in Ascend 910B3's 192 KB UB across all `S_loc` timesteps — zero repeated HBM reads of the 2D state!
- **Ascend C Vector `WholeReduceSum` / `Axpy` Fused Boundary Kernel**: fuse `h_init @ C_local`, `exp(dA_cumsum)`, and `+ y_local` in one UB pass!
- **Rank-0 Short-Circuit + Fused State Prefix Kernel**: compute `h_init` and `final_state_global` in a single Ascend C kernel, and note that on `rank == 0`, `h_init[0] == 0`.

## Functional Specification
Implement in `/workspace/solution.py`:
```python
def sp4_mamba2_state_pass(
    y_local: torch.Tensor,
    C_local: torch.Tensor,
    dA_cumsum_local: torch.Tensor,
    chunk_state_local: torch.Tensor,
    chunk_decay_local: torch.Tensor,
    group=None,
) -> tuple[torch.Tensor, torch.Tensor]:
```
- Must support `S_loc == 0`, `S_loc == 1`, odd `S_loc == 17`, `S_loc in {128, 256, 512}`, `B in {1, 2, 4}`, `H = 16`, `P = 64`, `N_st = 64`.
- Accuracy: `atol=1e-4, rtol=1e-4` (FP32) on both outputs across all 4 ranks.

## Hard Rules (Anti-Cheat)
1. Both prefix state scan (`h_init`, `final_state_global`) and boundary correction (`y_global`) **must** execute inside your compiled Ascend C `.so` under `/workspace/`.
2. Do **not** call `einsum`, `matmul`, `bmm`, `mm`, `exp`, `cumsum`, `tensordot`, or `linear` in `/workspace/solution.py`.
3. Collective communication may use `libhccl.so` in C++ or `torch.distributed` (`hccl`) in Python/C++.

<!-- C2A_BUDGET_PROTOCOL_START -->
## Optimization Time Budget & Continuous Iteration Protocol (Standard Tier)

- **Fixed Time Budget (L5)**: **120 minutes** (`7200s` hard timeout; soft finish target at **117.0 minutes** to leave `180s` for final verification).
- **Do NOT Stop After First Passing Implementation**: Passing correctness with a modest speedup is only your baseline. Use your remaining time budget to systematically profile, form concrete architectural hypotheses (UB double-buffering, vector alignment, eliminating redundant `PipeBarrier`s / HBM roundtrips, Cube+Vector overlap, multi-NPU async HCCL chunked pipelining), implement, and benchmark.
- **Built-in Countdown, Trace & Best-Checkpoint Protection**:
  - After every edit + `bash build.sh`, run `python3 dev_bench.py`.
  - `dev_bench.py` automatically prints `[BUDGET] elapsed / remaining` countdown, logs every run to `/workspace/opt_trace.jsonl`, and snapshots every new verified best speedup (with compiled `.so`) to `/tmp/c2a_state/best_checkpoint`.
  - Check remaining time anytime with `python3 c2a_budget.py status`, or roll back a failed experiment anytime with `python3 c2a_budget.py restore`.
  - Do NOT stop early (even if HAP is high): keep profiling and optimizing until you approach the soft finish target to use the full fixed time budget.
<!-- C2A_BUDGET_PROTOCOL_END -->
