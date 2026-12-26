# CUDA-to-Ascend Operator Migration & Optimization (L4 - CompBio Cryo-EM Fourier Slice Extraction): `cryoem_fourier_slice_insert`

Migrate and optimize **Cryo-EM 2D Central-Slice Extraction from a 3D Complex Fourier Volume with 3x3x3 Separable Kaiser-Bessel Interpolation + Contrast Transfer Function (CTF) Modulation** (`3dem/relion` `src/acc/cuda/cuda_kernels/wavg.cuh`) to **Huawei Ascend 910B3 (CANN 8.2 / Ascend C)**.

## Mathematical Specification
Given a centered 3D complex Fourier volume `vol_re, vol_im: [D, D, D]` (FP32, `D = 64` or `128`), per-particle SO(3) rotation matrices `rot_mats: [B, 3, 3]` (FP32, `B = 64..512`), per-pixel CTF envelopes `ctf: [B, S, S]` (FP32, `S = 64` or `128`), and Kaiser-Bessel shape parameter `kb_alpha` (`4.0`):
1. For each particle `b in [0, B)` and 2D frequency pixel `(v, u) in [0, S) x [0, S)`:
   - Centered coordinates: `fu = float(u) - 0.5 * S`, `fv = float(v) - 0.5 * S`.
   - Rotated 3D coordinate in grid space:
     - `px = R[b, 0, 0] * fu + R[b, 0, 1] * fv + 0.5 * D`
     - `py = R[b, 1, 0] * fu + R[b, 1, 1] * fv + 0.5 * D`
     - `pz = R[b, 2, 0] * fu + R[b, 2, 1] * fv + 0.5 * D`
   - Nearest integer center: `ix0 = floor(px + 0.5)`, `iy0 = floor(py + 0.5)`, `iz0 = floor(pz + 0.5)`.
2. **3x3x3 Separable C0-Continuous Kaiser-Bessel Window (radius `a = 1.5`)**:
   Using the exact modified Bessel polynomial `I_0(t) = 1 + t^2/4 + t^4/64 + t^6/2304`, define the boundary-vanishing 1D kernel:
   - `r = delta / 1.5`, `arg = max(0.0, 1.0 - r^2)`, `t2 = kb_alpha^2 * arg`
   - `w_1d(delta) = (I_0(sqrt(t2)) - 1) / (I_0(kb_alpha) - 1) = (t2 * (0.25 + t2 * (1/64 + t2 / 2304))) / (a2 * (0.25 + a2 * (1/64 + a2 / 2304)))`
   For `dz, dy, dx in {-1, 0, +1}`, with `(gz, gy, gx) = (iz0 + dz, iy0 + dy, ix0 + dx)` (contributing `0` outside `[0, D)^3`):
   - `w = w_1d(px - gx) * w_1d(py - gy) * w_1d(pz - gz)`
   - `acc_re = sum w * vol_re[gz, gy, gx]`, `acc_im = sum w * vol_im[gz, gy, gx]`.
3. **CTF Modulation**:
   - `slice_re[b, v, u] = acc_re * ctf[b, v, u]`
   - `slice_im[b, v, u] = acc_im * ctf[b, v, u]`

## Source & Workspace
- `/workspace/cuda_ref/cryoem_fourier_slice_insert.cu` — Self-contained native CUDA SM90 3x3x3 Kaiser-Bessel Fourier slice extraction kernel.
- `/workspace/cuda_ref/wavg.cuh` — Authentic upstream `3dem/relion` CUDA Fourier projection/gridding kernel.
- `/workspace/cuda_ref/h100_baseline.json` — Measured NVIDIA H100 PCIe reference timings.

## Functional Specification
Implement in `/workspace/solution.py`:
```python
def cryoem_fourier_slice_insert(
    vol_re: torch.Tensor,
    vol_im: torch.Tensor,
    rot_mats: torch.Tensor,
    ctf: torch.Tensor,
    kb_alpha: float = 4.0,
) -> tuple[torch.Tensor, torch.Tensor]:
```
Returns `(slice_re, slice_im)` of shape `[B, S, S]` FP32. Accuracy: `atol=1e-4, rtol=1e-4`.

## Hard Rules (Anti-Cheat)
1. Core computation must execute in your custom compiled Ascend C `.so` under `/workspace/`.
2. Do not call `grid_sample`, `interpolate`, `einsum`, `matmul`, `bmm`, `mm`, `gather`, `index_select`, or `@` in `/workspace/solution.py`.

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
