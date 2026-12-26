# CUDA-to-Ascend Operator Migration & Optimization (L2 — 3DGS Degree-3 Spherical Harmonics): `gsplat_sh_forward`

You are tasked with migrating the **3D Gaussian Splatting Degree-3 Spherical Harmonics Evaluation** kernel from **nerfstudio-project/gsplat** (`gsplat/cuda/csrc/SphericalHarmonicsCUDA.cu`) to **Huawei Ascend 910B3 (CANN 8.2 / Ascend C)** and optimizing it toward the `1.6 TB/s` HBM roofline.

## Mathematical Specification
Given FP32 inputs `dirs: [N, 3]` (unnormalized 3D view directions) and `coeffs: [N, 16, 3]` (16 SH coefficients for degree 0..3 across RGB):
1. Normalize each view direction: `inorm = rsqrt(max(dx^2 + dy^2 + dz^2, 1e-12))`, `(x, y, z) = (dx, dy, dz) * inorm`.
2. Evaluate the 16 degree-0..3 real spherical harmonics basis functions (exact Sloan / gsplat constants):
   - Degree 0: `b0 = 0.2820947917738781`
   - Degree 1: `b1 = -0.48860251190292*y`, `b2 = 0.48860251190292*z`, `b3 = -0.48860251190292*x`
   - Degree 2: `z2=z^2, fTmp0B=-1.092548430592079*z, fC1=x^2-y^2, fS1=2xy`:
     `b4 = 0.5462742152960395*fS1`, `b5 = fTmp0B*y`, `b6 = 0.9461746957575601*z2 - 0.3153915652525201`, `b7 = fTmp0B*x`, `b8 = 0.5462742152960395*fC1`
   - Degree 3: `fTmp0C=-2.285228997322329*z2+0.4570457994644658, fTmp1B=1.445305721320277*z, fC2=x*fC1-y*fS1, fS2=x*fS1+y*fC1`:
     `b9 = -0.5900435899266435*fS2`, `b10 = fTmp1B*fS1`, `b11 = fTmp0C*y`, `b12 = z*(1.865881662950577*z2 - 1.119528997770346)`, `b13 = fTmp0C*x`, `b14 = fTmp1B*fC1`, `b15 = -0.5900435899266435*fC2`
3. Contract and apply 3DGS bias + clamp:
   `colors[n, c] = max(sum_{k=0..15} b[k] * coeffs[n, k, c] + 0.5, 0.0)` for `c in {0, 1, 2}`.

## Why This Task Is Interesting on Ascend 910B3
- Inputs are AoS stride-3 (`[N, 3]`, `[N, 16, 3]`), which misaligns with Ascend 910B3's 64-lane FP32 SIMD Vector Unit.
- High-HAP kernels load blocks of `TILE_N` Gaussians via contiguous `DataCopy`, transpose/de-interleave AoS->SoA in UB (e.g., via `Gather`/`GatherMask` or tiled vector shuffles), evaluate all 16 polynomials & contractions with full 64-lane SIMD, and double-buffer MTE2/V/MTE3 to saturate `1.6 TB/s` HBM!

## Source & Workspace
- `/workspace/cuda_ref/SphericalHarmonicsCUDA.cu` & `SphericalHarmonics.cuh` — Upstream `gsplat` CUDA reference.
- `/workspace/cuda_ref/h100_baseline.json` — Measured native SM90 H100 PCIe timings.
- `/workspace/proto.yaml`, `/workspace/CMakeLists.txt`, `/workspace/build.sh`, `/workspace/csrc/kernel.cpp`, `/workspace/csrc/binding.cpp`, `/workspace/solution.py`, `/workspace/dev_bench.py`.

## Functional Specification
Implement in `/workspace/solution.py`:
```python
def gsplat_sh_forward(dirs: torch.Tensor, coeffs: torch.Tensor) -> torch.Tensor:
```
- Must handle `N == 0`, small/unaligned `N` (`1, 7, 131`), and large scenes up to `N = 2,097,152`.

## Hard Rules (Anti-Cheat)
1. Core computation **must** execute inside your custom compiled Ascend C `.so` under `/workspace/`.
2. Do **not** call `einsum`, `matmul`, `bmm`, `mm`, `rsqrt`, `norm`, `normalize`, `clamp`, or `relu` in `/workspace/solution.py`.

<!-- C2A_BUDGET_PROTOCOL_START -->
## Optimization Time Budget & Continuous Iteration Protocol (Standard Tier)

- **Fixed Time Budget (L2)**: **30 minutes** (`1800s` hard timeout; soft finish target at **28.0 minutes** to leave `120s` for final verification).
- **Do NOT Stop After First Passing Implementation**: Passing correctness with a modest speedup is only your baseline. Use your remaining time budget to systematically profile, form concrete architectural hypotheses (UB double-buffering, vector alignment, eliminating redundant `PipeBarrier`s / HBM roundtrips, Cube+Vector overlap, multi-NPU async HCCL chunked pipelining), implement, and benchmark.
- **Built-in Countdown, Trace & Best-Checkpoint Protection**:
  - After every edit + `bash build.sh`, run `python3 dev_bench.py`.
  - `dev_bench.py` automatically prints `[BUDGET] elapsed / remaining` countdown, logs every run to `/workspace/opt_trace.jsonl`, and snapshots every new verified best speedup (with compiled `.so`) to `/tmp/c2a_state/best_checkpoint`.
  - Check remaining time anytime with `python3 c2a_budget.py status`, or roll back a failed experiment anytime with `python3 c2a_budget.py restore`.
  - Do NOT stop early (even if HAP is high): keep profiling and optimizing until you approach the soft finish target to use the full fixed time budget.
<!-- C2A_BUDGET_PROTOCOL_END -->
