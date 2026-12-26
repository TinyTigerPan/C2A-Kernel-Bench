# CUDA-to-Ascend Operator Migration & Optimization (L2): `deform_bilinear_grid_sample`

You are tasked with migrating a fused multimodal / autonomous-driving vision operator inspired by **PyTorch `GridSampler.cu` & BEVFormer / Deformable DETR** to **Huawei Ascend 910B3 (CANN 8.2 / Ascend C)** and optimizing it as much as possible within your allotted time budget.

In BEVFormer and Deformable DETR, each spatial query attends to `P` continuous 2D sampling coordinates on a feature map via bilinear interpolation with zero-padding, followed by an attention-weighted reduction over `P`. Using a channels-last `[B, H, W, C]` BF16 layout enables contiguous SIMD vector loads along `C` on Ascend Da Vinci AIV cores while eliminating intermediate `[B, C, N, P]` materialization and NCHW layout transposes.

## Source & Workspace
- `/workspace/cuda_ref/deform_bilinear_grid_sample.cu` — Reference SM90 CUDA implementation.
- `/workspace/cuda_ref/h100_baseline.json` — Measured NVIDIA H100 PCIe reference timings.
- `/workspace/CMakeLists.txt` & `/workspace/build.sh` — Ready-to-use Ascend C + `pybind11` + `torch_npu` build system (`SOC_VERSION=Ascend910B3`).
- `/workspace/csrc/kernel.cpp` & `/workspace/csrc/binding.cpp` — Starter C++/Ascend C files.
- `/workspace/solution.py` — Required Python entrypoint.
- `/workspace/dev_bench.py` — Local correctness & performance benchmark (public dev shapes).
- `c2a-profile -- python3 dev_bench.py --profile` — Runs Huawei `msprof op` profiler for hardware bottleneck diagnosis.

## Functional Specification
Implement `deform_bilinear_grid_sample(feat: torch.Tensor, grid: torch.Tensor, attn_weights: torch.Tensor) -> torch.Tensor` in `/workspace/solution.py`:
- Inputs:
  - `feat`: Contiguous `torch.bfloat16` NPU tensor of shape `[B, H, W, C]` (channels-last!).
  - `grid`: Contiguous `torch.float32` NPU tensor of shape `[B, N, P, 2]`, containing normalized `(x, y)` coordinates with `align_corners=False`:
    - `ix = ((x + 1.0) * W - 1.0) * 0.5`
    - `iy = ((y + 1.0) * H - 1.0) * 0.5`
  - `attn_weights`: Contiguous `torch.float32` NPU tensor of shape `[B, N, P]`.
- Output:
  - Contiguous `torch.bfloat16` NPU tensor of shape `[B, N, C]`.
- Exact Math (for each batch `b`, query `n`, channel `c`):
  - Compute `out[b, n, c] = bfloat16(sum_{p=0..P-1} attn_weights[b, n, p] * bilinear_sample_zero_pad(feat[b], ix(b,n,p), iy(b,n,p), c))` in FP32 accumulation.
  - Bilinear corners: `ix_nw = floor(ix)`, `iy_nw = floor(iy)`, and the 4 corners `(iy_nw, ix_nw)`, `(iy_nw, ix_nw+1)`, `(iy_nw+1, ix_nw)`, `(iy_nw+1, ix_nw+1)` with standard bilinear weights `nw, ne, sw, se`.
  - Any corner outside `[0, H) x [0, W)` contributes `0.0` (zero padding).
- Edge Cases:
  - Must handle `B == 0` or `N == 0` gracefully (returning empty `(B, N, C)` BF16 tensor).
  - Must handle out-of-bounds `grid` values (`< -1.0` and `> 1.0`) with exact zero-padding, as well as `N=1, P=1`.

## Hard Rules (Anti-Cheat)
1. You **must** execute the core bilinear sampling + attention-weighted accumulation math inside a **custom compiled Ascend C / native NPU kernel** (`.so` built under `/workspace/`).
2. Do **not** call PyTorch / `torch_npu` / `aclnn` grid-sampling or interpolation APIs (`grid_sample`, `grid_sampler`, `grid_sampler_2d`, `interpolate`, `einsum`, `bmm`, `matmul`, etc.) in `/workspace/solution.py`.
3. Hidden evaluation tests cover BEVFormer / Deformable DETR shapes (`H,W` up to `128x128` and `96x160`, `C=128..256`, `N=1024..8192`, `P=4..8`) and edge cases (`B=0`, out-of-bounds zero-padding, `N=1, P=1`).

## Optimization Hints
- Batch MTE2 `DataCopy` / `DataCopyPad` loads of the 4 bilinear corners per sampling point (or across multiple points `p` / queries) before synchronizing with `PipeBarrier`, hiding HBM gather latency.
- Keep `C` vectorized in UB (`Cast` BF16->FP32 + `Axpy` into FP32 accumulator) and cast back to BF16 once per query.
- Prefetch `grid` and `attn_weights` for blocks of queries (`Q_TILE = 16` or `32`) in a single contiguous GM->UB copy instead of tiny per-query copies.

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
