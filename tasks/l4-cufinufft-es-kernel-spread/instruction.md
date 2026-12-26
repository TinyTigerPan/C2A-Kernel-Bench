# CUDA-to-Ascend Operator Migration & Optimization (L4 — Non-Uniform FFT Type-1 3D ES Spreading): `cufinufft_es_spread_3d`

You are tasked with migrating **cuFINUFFT**'s Type-1 3D Exponential-of-Semicircle (ES) non-uniform-to-uniform complex spreading kernel (`flatironinstitute/finufft`, `src/cuda/spreadinterp.cu`) to **Huawei Ascend 910B3 (CANN 8.2 / Ascend C)**.

## Mathematical Specification
Given `M` non-uniform 3D source coordinates `x, y, z: [M]` (FP32, in `[0, 2*pi)`), complex source strengths `c_re, c_im: [M]` (FP32), uniform grid dimension `N` (`N x N x N`), ES shape parameter `beta` (e.g. `13.8`), and even support width `w = 6` (`6 x 6 x 6 = 216` grid points per NU point):

For each non-uniform point `m in [0, M)`:
1. Rescale coordinates to grid units: `gx = x[m] * N / (2*pi)`, `gy = y[m] * N / (2*pi)`, `gz = z[m] * N / (2*pi)`.
2. Base grid indices (`half = w / 2`):
   `i0x = floor(gx) - (half - 1)`, `i0y = floor(gy) - (half - 1)`, `i0z = floor(gz) - (half - 1)`.
3. Separable 1D ES kernel evaluation for `k = 0 .. w - 1`:
   `s = (i0 + k) - g`, `phi(s) = exp(beta * (sqrt(max(0.0, 1.0 - (2*s/w)^2)) - 1.0))`.
4. Periodic accumulation onto `[N, N, N]`:
   For `kz, ky, kx in 0 .. w - 1`, let `iz = (i0z + kz) mod N`, `iy = (i0y + ky) mod N`, `ix = (i0x + kx) mod N` (non-negative modulo in `[0, N)`):
   ```
   grid_re[iz, iy, ix] += c_re[m] * phi(sx_kx) * phi(sy_ky) * phi(sz_kz)
   grid_im[iz, iy, ix] += c_im[m] * phi(sx_kx) * phi(sy_ky) * phi(sz_kz)
   ```

## Ascend 910B3 Optimization Insights
- Rather than contending on global FP32 atomics across `M * 216` scatter-adds, partition the output grid by **Z-slices** across AI Cores so each core owns a `[N, N]` complex plane in UB (`<= 32 KB` for `N <= 64`) — **100% deterministic, zero atomics, single HBM writeback**!
- Evaluate `floor`, `sqrt`, and `exp` via Ascend C vector intrinsics (`Cast(..., CAST_FLOOR)`, `Sqrt`, `Exp`) in UB batches.

## Source & Workspace
- `/workspace/cuda_ref/` — Upstream cuFINUFFT `upstream_spreadinterp.cu`, `upstream_spreadinterp_common.cuh`, standalone SM90 CUDA reference `cufinufft_es_spread_3d.cu`, and `h100_baseline.json`.
- `/workspace/proto.yaml`, `/workspace/CMakeLists.txt`, `/workspace/build.sh`, `/workspace/csrc/`, `/workspace/solution.py`, `/workspace/dev_bench.py`.

## Hard Rules (Anti-Cheat)
1. ES kernel evaluation and 3D periodic spreading **must** execute inside your custom compiled Ascend C `.so` under `/workspace/`.
2. Do **not** call `scatter_add_`, `scatter_add`, `index_add_`, `index_put_`, `torch.exp`, or `torch.sqrt` in `/workspace/solution.py`.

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
