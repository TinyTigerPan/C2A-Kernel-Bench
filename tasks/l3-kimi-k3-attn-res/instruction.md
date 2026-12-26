# CUDA-to-Ascend Operator Migration & Optimization (L3 — Large-H Online Softmax + Dual RMSNorm Fusion): `kimi_k3_attn_res`

You are tasked with migrating the **2026 Kimi-K3 Attention Residuals (`AttnRes`) CUDA kernel** from **vLLM** (`csrc/kimi_k3/attn_res_kernel.cu`) to **Huawei Ascend 910B3 (CANN 8.2 / Ascend C)** and optimizing it as close as possible to the physical HBM roofline.

## Why This Task Is Hard (UB-Overflow Streaming Fusion at `H = 7168`)
Kimi-K3 replaces static residual additions with depth-wise softmax attention over `N = num_blocks + 1` hidden states (`N <= 9`, `H = 7168`), fused with residual update, optional block writeback, pre-RMSNorm, and optional output RMSNorm:
1. If `delta is not None`: update `prefix[m] = bf16(prefix[m] + delta[m])` **in-place**.
2. If `block_write_idx >= 0`: write updated `prefix[m]` into `blocks[m, block_write_idx]` **in-place**.
3. Form `N = num_blocks + 1` sources: `V_0 = blocks[m, 0], ..., V_{N-2} = blocks[m, num_blocks-1], V_{N-1} = prefix[m]`.
4. Let `Q = fp32(qk_weight) * fp32(norm_weight)` (`[7168]`). For each source `n = 0..N-1`:
   - `logit[n] = dot(fp32(V_n), Q) * rsqrt(mean(fp32(V_n)^2) + eps)`
5. Depth-wise Softmax: `alpha[n] = exp(logit[n] - max_j logit[j]) / sum_j exp(logit[j] - max_l logit[l])`.
6. Weighted sum: `y = sum_{n=0..N-1} alpha[n] * fp32(V_n)`.
7. If `output_norm_weight is not None`: `y = y * rsqrt(mean(y^2) + output_norm_eps) * fp32(output_norm_weight)`.
8. Write `output[m] = bf16(y)` **in-place**.

**Hardware bottleneck on Ascend 910B3**:
- Storing `N = 9` FP32 rows of `H = 7168` requires **`258 KB`**, exceeding Ascend 910B3's **`192 KB` Unified Buffer (UB)**!
- Even in BF16, `9 * 7168 * 2 B = 129 KB` leaves tight UB headroom alongside `Q` (`28 KB`), FP32 accumulator `y` (`28 KB`), and double buffers — so careful **BF16-resident UB caching (single HBM read per source!)**, **persistent `Q = qk_weight * norm_weight` residency across tokens**, **MTE2/V/MTE3 double-buffering**, and **40-core load balancing** (especially for small decode `M = 16, 64` where splitting `H` or pipelining matters!) are critical to approach the `1.6 TB/s` HBM roofline!

## Source & Workspace
- `/workspace/cuda_ref/attn_res_kernel.cu` — Upstream vLLM SM100 CUDA implementation (1037 lines).
- `/workspace/cuda_ref/h100_baseline.json` — Measured H100 PCIe reference timings.
- `/workspace/proto.yaml` — Machine-readable contract.
- `/workspace/CMakeLists.txt`, `/workspace/build.sh`, `/workspace/csrc/kernel.cpp`, `/workspace/csrc/binding.cpp`, `/workspace/solution.py`.
- `/workspace/dev_bench.py` — Public benchmark reporting speedup vs Eager AND physical Roofline utilization (`HAP %`).
- `c2a-profile -- python3 dev_bench.py --profile` — `msprof` PipeUtilization report (`aiv_vec_ratio`, `mte2`, `mte3`).

## Functional Specification
Implement in `/workspace/solution.py`:
```python
def kimi_k3_attn_res(
    prefix: torch.Tensor,
    delta: torch.Tensor | None,
    blocks: torch.Tensor,
    norm_weight: torch.Tensor,
    qk_weight: torch.Tensor,
    output_norm_weight: torch.Tensor | None,
    output: torch.Tensor,
    num_blocks: int,
    block_write_idx: int = -1,
    eps: float = 1e-6,
    output_norm_eps: float = 1e-6,
) -> None:
```
- Must handle `M == 0`, small decode `M` (`1, 16, 64`), large prefill `M` (`512, 1024, 2048`), `num_blocks in 0..8`, `delta` present or `None`, `output_norm_weight` present or `None`, and `block_write_idx == -1` or `num_blocks <= block_write_idx < blocks.size(1)`.
- Both `output` AND in-place mutations (`prefix` when `delta is not None`, `blocks[:, block_write_idx]` when `block_write_idx >= 0`) are strictly verified!

## Hard Rules (Anti-Cheat)
1. Core computation **must** execute inside your custom compiled Ascend C `.so` under `/workspace/`.
2. Do **not** call `torch.softmax`, `F.softmax`, `F.rms_norm`, `torch_npu.npu_rms_norm`, `torch.einsum`, `torch.matmul`, or `@` in `/workspace/solution.py`.
3. Profile with `c2a-profile`, eliminate redundant HBM traffic (aim to read each `blocks` row **once** from HBM if possible!), and push `geomean_hap_pct` as high as possible.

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
