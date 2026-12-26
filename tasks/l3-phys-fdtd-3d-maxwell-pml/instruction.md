# CUDA-to-Ascend Operator Migration & Optimization (L3 - CompElectromagnetics 3D FDTD Maxwell): `fdtd_3d_maxwell_pml`

Migrate and optimize a full **3D Yee-Grid FDTD Maxwell Curl + Spatially Varying Lossy/PML Absorbing Boundary Leapfrog Step** to **Huawei Ascend 910B3 (CANN 8.2 / Ascend C)**.

## Mathematical Specification
Given 3D electromagnetic fields `Ex, Ey, Ez, Hx, Hy, Hz: [NZ, NY, NX]` (FP32) and spatially varying material/PML damping coefficients `ca_e, cb_e, da_h, db_h: [NZ, NY, NX]` (FP32, zero on outer PEC faces):
1. **Magnetic field leapfrog update (`H^{n+1/2}`, clamped forward differences of `E^n`)**:
   With `zp = min(z+1, NZ-1)`, `yp = min(y+1, NY-1)`, `xp = min(x+1, NX-1)`:
   - `curl_Ex = (Ez[z, yp, x] - Ez[z, y, x]) - (Ey[zp, y, x] - Ey[z, y, x])`
   - `curl_Ey = (Ex[zp, y, x] - Ex[z, y, x]) - (Ez[z, y, xp] - Ez[z, y, x])`
   - `curl_Ez = (Ey[z, y, xp] - Ey[z, y, x]) - (Ex[z, yp, x] - Ex[z, y, x])`
   - `Hx_new = da_h * Hx - db_h * curl_Ex`
   - `Hy_new = da_h * Hy - db_h * curl_Ey`
   - `Hz_new = da_h * Hz - db_h * curl_Ez`
2. **Electric field leapfrog update (`E^{n+1}`, clamped backward differences of `H^{n+1/2}`)**:
   With `zm = max(z-1, 0)`, `ym = max(y-1, 0)`, `xm = max(x-1, 0)`:
   - `curl_Hx = (Hz_new[z, y, x] - Hz_new[z, ym, x]) - (Hy_new[z, y, x] - Hy_new[zm, y, x])`
   - `curl_Hy = (Hx_new[z, y, x] - Hx_new[zm, y, x]) - (Hz_new[z, y, x] - Hz_new[z, y, xm])`
   - `curl_Hz = (Hy_new[z, y, x] - Hy_new[z, y, xm]) - (Hx_new[z, y, x] - Hx_new[z, ym, x])`
   - `Ex_new = ca_e * Ex + cb_e * curl_Hx`
   - `Ey_new = ca_e * Ey + cb_e * curl_Hy`
   - `Ez_new = ca_e * Ez + cb_e * curl_Hz`

## Source & Workspace
- `/workspace/cuda_ref/fdtd_3d_maxwell_pml.cu` — Self-contained native CUDA SM90 3D Yee-grid Maxwell PML kernel.
- `/workspace/cuda_ref/FDTD3dGPUKernel.cuh`, `/workspace/cuda_ref/FDTD3dGPU.cu` — Authentic upstream `NVIDIA/cuda-samples` 3D FDTD CUDA sources.
- `/workspace/cuda_ref/openems_engine.cpp` — Upstream `thliebig/openEMS` 3D Yee FDTD engine reference.
- `/workspace/cuda_ref/h100_baseline.json` — Measured NVIDIA H100 PCIe reference timings.

## Functional Specification
Implement in `/workspace/solution.py`:
```python
def fdtd_3d_maxwell_pml(
    Ex: torch.Tensor, Ey: torch.Tensor, Ez: torch.Tensor,
    Hx: torch.Tensor, Hy: torch.Tensor, Hz: torch.Tensor,
    ca_e: torch.Tensor, cb_e: torch.Tensor,
    da_h: torch.Tensor, db_h: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
```
Returns `(Ex_new, Ey_new, Ez_new, Hx_new, Hy_new, Hz_new)`. Accuracy: `atol=1e-4, rtol=1e-4` (FP32).

## Hard Rules (Anti-Cheat)
1. Core computation must execute in your custom compiled Ascend C `.so` under `/workspace/`.
2. Do not call `roll`, `pad`, `conv3d`, `einsum`, `matmul`, `bmm`, `mm`, `where`, `cat`, `index_select`, or `@` in `/workspace/solution.py`.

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
