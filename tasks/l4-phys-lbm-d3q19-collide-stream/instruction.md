# CUDA-to-Ascend Operator Migration & Optimization (L4 - Computational Fluid Dynamics 3D Lattice Boltzmann): `lbm_d3q19_collide_stream`

Migrate and optimize the **3D Lattice Boltzmann Method (`LBM D3Q19`) Fused Pull-Streaming + Half-Way Bounce-Back Solid Obstacles + Macroscopic Moments + 2nd-Order Equilibrium + BGK Collision** kernel (`FluidX3D` / `Sailfish`) to **Huawei Ascend 910B3 (CANN 8.2 / Ascend C)**.

## Mathematical Specification
Given 3D lattice distributions `f_in: [NZ, NY, NX, 19]` (FP32), solid obstacle mask `solid: [NZ, NY, NX]` (UINT8, `1` = solid, `0` = fluid), and BGK relaxation frequency `omega = 1/tau`:
1. Solid cells (`solid[z,y,x] != 0`): `rho = 0`, `vel = (0,0,0)`, `f_out = f_in`.
2. Fluid cells (`solid[z,y,x] == 0`):
   - **Pull-streaming with periodic wraparound & bounce-back**: for each D3Q19 direction `q in 0..18`, neighbor `(sz, sy, sx) = ((z - cz[q]) % NZ, (y - cy[q]) % NY, (x - cx[q]) % NX)`. If `solid[sz,sy,sx] != 0`, `f_loc[q] = f_in[z,y,x, opp[q]]`; else `f_loc[q] = f_in[sz,sy,sx, q]`.
   - **Macroscopic moments**: `rho = sum_q f_loc[q]`, `u = (sum_q c_q * f_loc[q]) / rho`.
   - **2nd-order D3Q19 equilibrium + BGK collision**:
     `feq[q] = w[q] * rho * (1 + 3*(c_q · u) + 4.5*(c_q · u)^2 - 1.5*||u||^2)`,
     `f_out[z,y,x,q] = (1 - omega) * f_loc[q] + omega * feq[q]`.

## Source & Workspace
- `/workspace/cuda_ref/lbm_d3q19.cu` — Self-contained native CUDA D3Q19 kernel.
- `/workspace/cuda_ref/sailfish_lbm.cu`, `/workspace/cuda_ref/fluidx3d_kernel.cpp` — Upstream `sailfish-team/sailfish` & `ProjectPhysX/FluidX3D` references.
- `/workspace/cuda_ref/h100_baseline.json` — Measured H100 PCIe reference timings.

## Functional Specification
Implement in `/workspace/solution.py`:
```python
def lbm_d3q19_collide_stream(
    f_in: torch.Tensor,
    solid: torch.Tensor,
    omega: float = 1.25,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
```
Returns `(f_out, rho, vel)`. Accuracy: `atol=1e-4, rtol=1e-4` (FP32).

## Hard Rules (Anti-Cheat)
1. Core computation must execute in your custom compiled Ascend C `.so` under `/workspace/`.
2. Do not call `roll`, `where`, `einsum`, `matmul`, `bmm`, `mm`, `conv3d`, or `@` in `/workspace/solution.py`.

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
