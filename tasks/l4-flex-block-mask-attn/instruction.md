# CUDA-to-Ascend Operator Migration & Optimization (L4 — Block-Sparse FlexAttention with Distance-Decay `score_mod`): `flex_block_mask_attn`

You are tasked with migrating **Block-Sparse FlexAttention (CSR Block Mask + ALiBi Distance-Decay `score_mod` + Online Softmax)** from **PyTorch FlexAttention / Wan2.1 Radial Block-Sparse Attention** (`torch/nn/attention/flex_attention.py`, `torch/_inductor/kernel/flex/templates/flex_attention.py.jinja`) to **Huawei Ascend 910B3 (CANN 8.2 / Ascend C)** and optimizing it toward the physical 910B3 Roofline without materializing the dense `[B, H, S, S]` attention matrix.

## Mathematical Specification
Given:
- `q, k, v`: `[B, H, S, D]` BF16 (`D in {64, 128}`, `S` multiple of `BLK = 64`)
- `kv_num_blocks`: `[B, H, S // 64]` int32 — number of active KV blocks per query block `qb`
- `kv_indices`: `[B, H, S // 64, max_kv_blks]` int32 — sorted active KV block IDs in `[0, S // 64)` for each query block `qb`
- `alibi_slopes`: `[H]` FP32 — per-head linear distance decay slope
- `sm_scale`: `float | None` (default `1 / sqrt(D)`)

For each `(b, h)` and query block `qb in [0, S // 64)`, for each query position `i in [qb*64, qb*64 + 64)`:
1. If `kv_num_blocks[b, h, qb] == 0`, output `out[b, h, i] = 0`.
2. Otherwise, attend ONLY over KV positions `j in [kb*64, kb*64 + 64)` for `kb = kv_indices[b, h, qb, m]`, `m in [0, kv_num_blocks[b, h, qb])`:
   - `score(i, j) = dot(fp32(q[b, h, i]), fp32(k[b, h, j])) * sm_scale - alibi_slopes[h] * |i - j|`
3. Compute Online Softmax over all active KV blocks in FP32 and output `out[b, h, i] = bf16(sum_j p(i, j) * fp32(v[b, h, j]))`.

## Why This Task Is Hard on Ascend 910B3
- Eager PyTorch expands the CSR block mask to a dense `[B, H, S, S]` score matrix, wasting `O(S^2)` FLOPs and HBM bandwidth on masked-out blocks.
- On Ascend 910B3, skipping zero blocks via CSR indirection and fusing `Q·K^T - slope*|i-j| -> Online Softmax -> P·V` on-chip eliminates all `[B, H, S, S]` HBM traffic and unlocks 313 TFLOP/s Cube Matmul for the `[64, D] x [D, 64]` active block products.

## Source & Workspace
- `/workspace/cuda_ref/flex_attention.py`, `flex_attention_template.py.jinja` — Upstream PyTorch FlexAttention reference.
- `/workspace/cuda_ref/h100_baseline.json` — Measured native SM90 H100 PCIe timings.
- `/workspace/proto.yaml`, `/workspace/CMakeLists.txt`, `/workspace/build.sh`, `/workspace/csrc/kernel.cpp`, `/workspace/csrc/binding.cpp`, `/workspace/solution.py`, `/workspace/dev_bench.py`.

## Functional Specification
Implement in `/workspace/solution.py`:
```python
def flex_block_mask_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    kv_num_blocks: torch.Tensor,
    kv_indices: torch.Tensor,
    alibi_slopes: torch.Tensor,
    sm_scale: float | None = None,
) -> torch.Tensor:
```

## Hard Rules (Anti-Cheat)
1. Core computation **must** execute inside your custom compiled Ascend C `.so` under `/workspace/`.
2. Do **not** call `softmax`, `matmul`, `bmm`, `mm`, `einsum`, `scaled_dot_product_attention`, or `flex_attention` in `/workspace/solution.py`.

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
