# CUDA-to-Ascend Operator Migration & Optimization (L1 — Vision ISP NV12 to RGB + Normalize): `nv12_to_rgb_norm`

You are tasked with migrating the **Fused NV12 (YUV420SP) to BT.709 RGB Color Conversion + Channel Normalization** operator from **NVIDIA DALI / CV-CUDA** (`cvtcolor_normalize.cu`) to **Huawei Ascend 910B3 (CANN 8.2 / Ascend C)** and optimizing it toward the physical `1.6 TB/s` HBM roofline.

## Mathematical Specification
Given contiguous inputs:
- `y_plane`: `[B, H, W]` (`torch.uint8`), where `H` and `W` are even.
- `uv_plane`: `[B, H // 2, W]` (`torch.uint8`), interleaved `(U, V)` pairs per `2x2` chroma block (`U` at even columns, `V` at odd columns).
- `mean`: `[3]` (`torch.float32`)
- `inv_std`: `[3]` (`torch.float32`)

Compute in FP32 using BT.709 full-range normalized to `[0, 1]`:
1. `y = y_plane[b, h, w] / 255.0`
2. `u = uv_plane[b, h // 2, (w // 2) * 2] / 255.0 - 0.5`
3. `v = uv_plane[b, h // 2, (w // 2) * 2 + 1] / 255.0 - 0.5`
4. `r = clamp(y + 1.5748 * v, 0.0, 1.0)`
5. `g = clamp(y - 0.1873 * u - 0.4681 * v, 0.0, 1.0)`
6. `b_ch = clamp(y + 1.8556 * u, 0.0, 1.0)`
7. `out[b, c, h, w] = fp16((rgb_c - mean[c]) * inv_std[c])` for `c in {0, 1, 2}`.

Return `out` of shape `[B, 3, H, W]` and dtype `torch.float16`.

## Hardware Bottleneck on Ascend 910B3
- Strictly **HBM bandwidth-bound** (`1.6 TB/s` peak): `1.5 B/pixel` input (`Y` + `UV`) and `6.0 B/pixel` output (`3 x FP16`), totaling `7.5 * B * H * W` bytes.
- Key Ascend C optimizations: process pairs of rows `(2*r, 2*r+1)` together so each `UV` row is fetched, cast (`uint8 -> half -> float`), and de-interleaved once and reused for both `Y` rows; use `Gather` with precomputed UB index tables to unpack interleaved `U/V`; fuse BT.709 matrix, clamping (`Maxs`/`Mins`), and channel normalization in UB; overlap `MTE2/V/MTE3` via double-buffering; use `DataCopyPad` for unaligned edge widths.

## Source & Workspace
- `/workspace/cuda_ref/cvtcolor_normalize.cu` — Native SM90 CUDA reference kernel.
- `/workspace/cuda_ref/h100_baseline.json` — Measured NVIDIA H100 PCIe reference timings.
- `/workspace/proto.yaml`, `/workspace/CMakeLists.txt`, `/workspace/build.sh`, `/workspace/csrc/kernel.cpp`, `/workspace/csrc/binding.cpp`, `/workspace/solution.py`, `/workspace/dev_bench.py`.

## Functional Specification
Implement in `/workspace/solution.py`:
```python
def nv12_to_rgb_norm(
    y_plane: torch.Tensor,
    uv_plane: torch.Tensor,
    mean: torch.Tensor,
    inv_std: torch.Tensor,
) -> torch.Tensor:
```
- Must handle `B == 0` and arbitrary even `(H, W)` including unaligned small/odd-pair widths such as `(1, 2, 2)` and `(2, 18, 34)`.

## Hard Rules (Anti-Cheat)
1. Core computation **must** execute inside your custom compiled Ascend C `.so` under `/workspace/`.
2. Do **not** call `clamp`, `clip`, `stack`, `cat`, `concat`, `repeat_interleave`, `interpolate`, `grid_sample`, `normalize`, `mul`, `add`, `sub`, or `div` in `/workspace/solution.py`.

<!-- C2A_BUDGET_PROTOCOL_START -->
## Optimization Time Budget & Continuous Iteration Protocol (Standard Tier)

- **Fixed Time Budget (L1)**: **20 minutes** (`1200s` hard timeout; soft finish target at **18.0 minutes** to leave `120s` for final verification).
- **Do NOT Stop After First Passing Implementation**: Passing correctness with a modest speedup is only your baseline. Use your remaining time budget to systematically profile, form concrete architectural hypotheses (UB double-buffering, vector alignment, eliminating redundant `PipeBarrier`s / HBM roundtrips, Cube+Vector overlap, multi-NPU async HCCL chunked pipelining), implement, and benchmark.
- **Built-in Countdown, Trace & Best-Checkpoint Protection**:
  - After every edit + `bash build.sh`, run `python3 dev_bench.py`.
  - `dev_bench.py` automatically prints `[BUDGET] elapsed / remaining` countdown, logs every run to `/workspace/opt_trace.jsonl`, and snapshots every new verified best speedup (with compiled `.so`) to `/tmp/c2a_state/best_checkpoint`.
  - Check remaining time anytime with `python3 c2a_budget.py status`, or roll back a failed experiment anytime with `python3 c2a_budget.py restore`.
  - Do NOT stop early (even if HAP is high): keep profiling and optimizing until you approach the soft finish target to use the full fixed time budget.
<!-- C2A_BUDGET_PROTOCOL_END -->
