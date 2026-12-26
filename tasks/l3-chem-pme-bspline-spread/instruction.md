# CUDA-to-Ascend Operator Migration & Optimization (L3 - CompChem MD): `pme_bspline_spread`

Migrate and optimize **Particle-Mesh Ewald (PME) Order-4 Cardinal B-Spline Charge Spreading onto a Periodic 3D FFT Grid** (`openmm/openmm`, `platforms/common/src/kernels/pme.cc` / `pme.cu`) to **Huawei Ascend 910B3 (CANN 8.2 / Ascend C)**.

## Mathematical Specification
Given:
- `coords: [M, 3]` (FP32, scaled fractional coordinates in `[0, grid_size)`)
- `charges: [M]` (FP32)
- `grid_size: int` (default `32`, cubic grid `[N_g, N_g, N_g]`)

For each atom `m in 0..M-1`:
1. Along each axis `d in {x, y, z}`, let `i_d = floor(coords[m, d]) mod N_g` and `u_d = coords[m, d] - floor(coords[m, d]) in [0, 1)`.
2. Compute exact order-4 cubic cardinal B-spline weights:
   - `w_0(u) = (1 - u)^3 / 6`
   - `w_1(u) = (3u^3 - 6u^2 + 4) / 6`
   - `w_2(u) = (-3u^3 + 3u^2 + 3u + 1) / 6`
   - `w_3(u) = u^3 / 6`
3. Spread `charges[m] * wx[dx] * wy[dy] * wz[dz]` onto periodic grid points `grid[(ix + dx) % N_g, (iy + dy) % N_g, (iz + dz) % N_g]` for `dx, dy, dz in {0, 1, 2, 3}` (64 grid points per atom).

## Source & Workspace
- `/workspace/cuda_ref/pme_bspline_spread.cu` — Self-contained native CUDA kernel.
- `/workspace/cuda_ref/openmm_pme.cu` — Upstream `openmm/openmm` PME kernel source.
- `/workspace/cuda_ref/h100_baseline.json` — Measured H100 PCIe reference timings.

## Functional Specification
Implement in `/workspace/solution.py`:
```python
def pme_bspline_spread(
    coords: torch.Tensor,
    charges: torch.Tensor,
    grid_size: int = 32,
) -> torch.Tensor:
```
Accuracy: `atol=2e-3, rtol=2e-3`.

## Hard Rules (Anti-Cheat)
1. Core computation must execute in your custom compiled Ascend C `.so` under `/workspace/`.
2. Do not call `scatter_add_`, `scatter_add`, `index_add_`, `index_add`, `index_put_`, `index_put`, or `bincount` in `/workspace/solution.py`.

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
