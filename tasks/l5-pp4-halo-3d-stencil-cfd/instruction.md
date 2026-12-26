# CUDA-to-Ascend Operator Migration & Optimization (L5 — 4-NPU Z-Slab 3D 27-Point Periodic Stencil with HCCS Halo Exchange): `pp4_halo_3d_stencil_cfd`

You are tasked with migrating and co-designing a **4-NPU Domain-Decomposed 3D 27-Point Periodic Stencil with Ring HCCS Halo Exchange** operator inspired by **NVIDIA Multi-GPU CFD / Jacobi Halo Exchange** (`NVIDIA/multi-gpu-programming-models`) onto a **4x Huawei Ascend 910B3 full-mesh HCCS** node (CANN 8.2 / Ascend C / HCCL).

## Hardware Environment (4x Ascend 910B3 HCCS)
Inside this container, **4 physical Ascend 910B3 NPUs** (full-mesh HCCS interconnected, 1.6 TB/s HBM / 196 GB/s HCCS per NPU) are mounted as logical devices `npu:0..3`.
Your operator runs across all **`world_size = 4` ranks** in parallel (`torch.multiprocessing.spawn` with `hccl`).

## Mathematical Specification
A 3D periodic volume `[4 * NZ_loc, NY, NX]` is decomposed along the Z axis into 4 slabs across ranks `r in {0, 1, 2, 3}`.

On each rank `r`:
- `u_local`: `[NZ_loc, NY, NX]` FP32, contiguous (`NZ_loc in {16, 24, 32}`, `NY, NX in {64, 96, 128}`).
- `weights`: `[3, 3, 3]` FP32, contiguous (`weights[dz+1, dy+1, dx+1]` for `dz, dy, dx in {-1, 0, +1}`).

Compute on each rank `r`:
1. **Periodic Ring Z-Halo Exchange**:
   - Send plane `u_local[0]` to `prev = (r - 1) % 4`, receive `halo_hi` (`z = NZ_loc`) from `next = (r + 1) % 4`.
   - Send plane `u_local[NZ_loc - 1]` to `next = (r + 1) % 4`, receive `halo_lo` (`z = -1`) from `prev = (r - 1) % 4`.
2. **Exact Periodic 3D 27-Point Stencil** for every `(z, y, x)`:
   `u_next[z, y, x] = sum_{dz,dy,dx in {-1,0,1}} weights[dz+1, dy+1, dx+1] * u_pad[z + 1 + dz, (y + dy) % NY, (x + dx) % NX]`
   where `u_pad[0] = halo_lo`, `u_pad[1..NZ_loc] = u_local`, `u_pad[NZ_loc+1] = halo_hi`.
3. Return `u_next` (`[NZ_loc, NY, NX]`, FP32) on each rank `r`.

## Why This Task Is Hard (L5 Halo Comm-Comp Overlap + 3D Stencil Vectorization)
Naive PyTorch Eager blocks waiting for halo exchange, allocates 3 full padded 3D volume copies via `torch.cat` along Z, Y, and X, and runs `F.conv3d`.
To beat Eager and approach the 4-NPU Roofline (`HAP %`):
- **True Comm-Comp Overlap**: issue async `batch_isend_irecv` (or C++ `HcclSend`/`HcclRecv` on a comm stream) for the 2 boundary Z-planes while simultaneously computing interior planes `z in [1, NZ_loc - 2]` in Ascend C on the compute stream, then compute `z = 0` and `z = NZ_loc - 1` once halos arrive!
- **Zero-Padding Periodic Ascend C `stencil3d_27pt_kernel`**: read rows directly from `u_local` / `halo_lo` / `halo_hi` with periodic Y/X wrap in UB via `DataCopyPad` + `Axpy` — zero padded volume copies in HBM!

## Functional Specification
Implement in `/workspace/solution.py`:
```python
def pp4_halo_3d_stencil_cfd(
    u_local: torch.Tensor,
    weights: torch.Tensor,
    group=None,
) -> torch.Tensor:
```
- Must handle `NZ_loc == 1`, `NZ_loc == 2`, odd dimensions `(5, 17, 23)`, and benchmark grids `(16, 64, 64)` through `(32, 128, 128)`.
- Accuracy: `atol=1e-4, rtol=1e-4` (FP32) across all 4 ranks.

## Hard Rules (Anti-Cheat)
1. The 3D 27-point stencil computation **must** execute inside your compiled Ascend C `.so` under `/workspace/`.
2. Do **not** call `conv3d`, `roll`, `pad`, `unfold`, `correlate`, or `fft` in `/workspace/solution.py`.
3. Collective/P2P halo exchange may use `libhccl.so` in C++ or `torch.distributed` (`hccl`) in Python/C++.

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
