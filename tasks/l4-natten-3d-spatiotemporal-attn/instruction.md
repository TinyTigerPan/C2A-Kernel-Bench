# CUDA-to-Ascend Operator Migration & Optimization (L4 — 3D Spatio-Temporal Neighborhood Attention): `natten_3d_spatiotemporal_attn`

You are tasked with migrating **3D Spatio-Temporal Neighborhood Attention (`na3d`) with 3D Relative Position Bias (`rpb`)** from **SHI-Labs/NATTEN** (`csrc/include/natten/cuda/fna/kernel_forward.h`, `na_utils.cuh`, `fna_reference_forward.hpp`) to **Huawei Ascend 910B3 (CANN 8.2 / Ascend C)** and optimizing it toward the physical 910B3 Roofline without materializing 3D im2col patches or `[B, T, H_img, W_img, Heads, kt*kh*kw]` attention tensors in HBM.

## Mathematical Specification
Given BF16 `q, k, v: [B, T, H_img, W_img, Heads, D]` (`D in {32, 64}`), FP32 `rpb: [Heads, 2*kt - 1, 2*kh - 1, 2*kw - 1]`, odd kernel sizes `kt` (`3`), `kh` (`3` or `5`), `kw` (`3` or `5`) with `kt <= T, kh <= H_img, kw <= W_img`, and optional `sm_scale: float` (default `1 / sqrt(D)`):

For each token `(b, t, i, j, h)` with `nt = kt // 2`, `nh = kh // 2`, `nw = kw // 2`:
1. Exact NATTEN 3D boundary-clamped window start (every token attends to exactly `kt * kh * kw` neighbors):
   - `t_start = clamp(t - nt, 0, T - kt)`
   - `h_start = clamp(i - nh, 0, H_img - kh)`
   - `w_start = clamp(j - nw, 0, W_img - kw)`
2. For each neighbor `(dt, dh, dw) in [0, kt) x [0, kh) x [0, kw)` at `(tt = t_start + dt, yy = h_start + dh, xx = w_start + dw)`:
   - Relative position bias indices: `rt = (tt - t) + (kt - 1)`, `rh = (yy - i) + (kh - 1)`, `rw = (xx - j) + (kw - 1)`.
   - FP32 logit: `s[dt, dh, dw] = dot(fp32(q[b, t, i, j, h]), fp32(k[b, tt, yy, xx, h])) * sm_scale + rpb[h, rt, rh, rw]`.
3. Softmax over all `kt * kh * kw` neighbors in FP32: `p = softmax(s)`.
4. Output in BF16: `out[b, t, i, j, h] = bf16(sum_{dt, dh, dw} p[dt, dh, dw] * fp32(v[b, tt, yy, xx, h]))`.

## Why This Task Is Hard on Ascend 910B3
- Eager PyTorch creates `kt * kh * kw` (`27` or `75`) 3D shifted views and writes `[B, T, H_img, W_img, Heads, kt*kh*kw]` to HBM.
- On Ascend 910B3, fusing `Q·K + rpb -> Softmax -> P·V` inside UB eliminates HBM score/im2col materialization. Advanced kernels tile 3D spatio-temporal halos `(tile_T+kt-1) x (tile_H+kh-1) x (tile_W+kw-1)` in UB/L1 and batch queries onto the Cube Matrix Unit (313 TFLOP/s BF16).

## Source & Workspace
- `/workspace/cuda_ref/kernel_forward.h`, `na_utils.cuh`, `fna_reference_forward.hpp` — Upstream `SHI-Labs/NATTEN` CUDA reference.
- `/workspace/cuda_ref/h100_baseline.json` — Measured native SM90 H100 PCIe timings.
- `/workspace/proto.yaml`, `/workspace/CMakeLists.txt`, `/workspace/build.sh`, `/workspace/csrc/kernel.cpp`, `/workspace/csrc/binding.cpp`, `/workspace/solution.py`, `/workspace/dev_bench.py`.

## Functional Specification
Implement in `/workspace/solution.py`:
```python
def natten_3d_spatiotemporal_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    rpb: torch.Tensor,
    kt: int,
    kh: int,
    kw: int,
    sm_scale: float | None = None,
) -> torch.Tensor:
```

## Hard Rules (Anti-Cheat)
1. Core computation **must** execute inside your custom compiled Ascend C `.so` under `/workspace/`.
2. Do **not** call `softmax`, `matmul`, `bmm`, `mm`, `einsum`, `unfold`, `scaled_dot_product_attention`, `na3d`, or `na2d` in `/workspace/solution.py`.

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
