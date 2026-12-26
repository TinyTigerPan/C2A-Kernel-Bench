# CUDA-to-Ascend Operator Migration & Optimization (L3 — 2D Local Neighborhood Attention): `natten_2d_neighborhood_attn`

You are tasked with migrating **2D Local Neighborhood Attention (`na2d`, kernel size `K=5` or `K=7`) with Relative Position Bias (`rpb`)** from **SHI-Labs/NATTEN** (`csrc/include/natten/cuda/fna/kernel_forward.h` & `csrc/include/natten/cuda/reference/fna_reference_forward.hpp`) to **Huawei Ascend 910B3 (CANN 8.2 / Ascend C)** and optimizing it toward the physical 910B3 Roofline without materializing the `[B, H, W, Heads, K*K]` attention matrix to HBM.

## Mathematical Specification
Given BF16 `q, k, v: [B, H, W, Heads, D]` (`D = 64`), FP32 `rpb: [Heads, 2*K - 1, 2*K - 1]`, odd `kernel_size: int` (`K in {5, 7}`, `K <= min(H, W)`), and optional `scale: float` (default `1 / sqrt(D)`):
For each `(b, i, j, h)` with `nh = K // 2`:
1. Exact NATTEN non-padded window start:
   - `ni_start = clamp(i - nh, 0, H - K)`
   - `nj_start = clamp(j - nh, 0, W - K)`
2. For each neighbor `(ki, kj) in [0, K) x [0, K)` at `(y = ni_start + ki, x = nj_start + kj)`:
   - Relative position bias indices: `rpb_i = (y - i) + (K - 1)`, `rpb_j = (x - j) + (K - 1)` (guaranteed in `[0, 2*K - 2]`).
   - Logit in FP32: `s[ki, kj] = dot(fp32(q[b, i, j, h]), fp32(k[b, y, x, h])) * scale + rpb[h, rpb_i, rpb_j]`.
3. Softmax over the `K * K` neighborhood in FP32: `p = softmax(s)`.
4. Output in BF16: `out[b, i, j, h] = bf16(sum_{ki, kj} p[ki, kj] * fp32(v[b, y, x, h]))`.

## Why This Task Is Hard on Ascend 910B3
- Eager PyTorch unfolds `K*K` (`25` or `49`) spatial copies of `K` and `V` and materializes `[B, H, W, Heads, K*K]` scores in HBM.
- On Ascend 910B3, fusing `Q·K + rpb -> Softmax -> P·V` inside UB eliminates `[B, H, W, Heads, K*K]` HBM writes completely. Advanced implementations tile a 2D spatial halo `(tile_H + K - 1) x (tile_W + K - 1)` of `K, V` in UB (reusing each pixel up to 49x!) and use vectorized multi-query SIMD or Cube matmul!

## Source & Workspace
- `/workspace/cuda_ref/kernel_forward.h`, `fna_reference_forward.hpp`, `na_utils.cuh` — Upstream `SHI-Labs/NATTEN` CUDA reference.
- `/workspace/cuda_ref/h100_baseline.json` — Measured native SM90 H100 PCIe timings.
- `/workspace/proto.yaml`, `/workspace/CMakeLists.txt`, `/workspace/build.sh`, `/workspace/csrc/kernel.cpp`, `/workspace/csrc/binding.cpp`, `/workspace/solution.py`, `/workspace/dev_bench.py`.

## Functional Specification
Implement in `/workspace/solution.py`:
```python
def natten_2d_neighborhood_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    rpb: torch.Tensor,
    kernel_size: int,
    scale: float | None = None,
) -> torch.Tensor:
```

## Hard Rules (Anti-Cheat)
1. Core computation **must** execute inside your custom compiled Ascend C `.so` under `/workspace/`.
2. Do **not** call `softmax`, `matmul`, `bmm`, `mm`, `einsum`, `unfold`, `scaled_dot_product_attention`, or `na2d` in `/workspace/solution.py`.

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
