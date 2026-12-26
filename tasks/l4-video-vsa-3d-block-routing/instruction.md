# CUDA-to-Ascend Migration & Optimization (L4 — FastVideo VSA 3D Spatio-Temporal Cuboid-Pooled Video Sparse Attention): `vsa_3d_block_routing_forward`

You are tasked with migrating **Video Sparse Attention (VSA)** with 3D spatio-temporal `(2, 4, 4)` cuboid pooling and dynamic Top-K cuboid routing (inspired by `hao-ai-lab/FastVideo` for Wan2.1 video diffusion) from NVIDIA H100 SM90 CUDA to **Huawei Ascend 910B3 (CANN 8.2 / Ascend C)**.

## Algorithmic Specification
Given contiguous BF16 tensors `q, k, v` of shape `[B, H, T, Y, X, D]` (`D = 128`, `T % 2 == 0`, `Y % 4 == 0`, `X % 4 == 0`) and integer `topk_cuboids`:
1. **3D Cuboid Partitioning (`(ct, cy, cx) = (2, 4, 4)` -> 32 tokens per cuboid)**:
   - Let `NT = T // 2`, `NY = Y // 4`, `NX = X // 4`, and `M = NT * NY * NX` total cuboids.
   - Cuboid ID is `c = (t_b * NY + y_b) * NX + x_b` (`0 <= c < M`); intra-cuboid token index is `s = (dt * 4 + dy) * 4 + dx` (`0 <= s < 32`).
2. **FP32 Cuboid Mean Pooling**:
   - Compute `Q_pool[b, h, c, :] = mean_{s=0..31} float(q[b, h, c, s, :])` and `K_pool[b, h, c, :] = mean_{s=0..31} float(k[b, h, c, s, :])`.
3. **Cuboid-Level Routing with Deterministic Tie-Breaking**:
   - Compute FP32 cuboid routing scores `S[c, m] = dot(Q_pool[c], K_pool[m])` for all `m in 0..M-1`.
   - Select `K_eff = min(topk_cuboids, M)` cuboids with the highest scores, **breaking ties by smaller cuboid ID `m`**.
4. **Fused Sparse Scaled Dot-Product Attention (Zero `[B, H, N, N]` HBM Materialization)**:
   - For each of the 32 query tokens in cuboid `c`, compute full FP32 scaled dot-product attention (`scale = 1 / sqrt(128)`) over all `32 * K_eff` tokens in the selected `K_eff` key/value cuboids using online softmax.
   - Cast output back to BF16 and scatter to `[B, H, T, Y, X, 128]`.

## Workspace
- `/workspace/cuda_ref/vsa_3d_block_routing.cu` — Standalone H100 SM90 CUDA reference calibrated in `h100_baseline.json`.
- `/workspace/cuda_ref/fastvideo_block_sparse_h100.cu` — Upstream `hao-ai-lab/FastVideo` H100 block-sparse attention kernel.
- `/workspace/cuda_ref/h100_baseline.json` — Measured H100 PCIe latencies.
- `/workspace/proto.yaml`, `/workspace/CMakeLists.txt`, `/workspace/build.sh`, `/workspace/csrc/kernel.cpp`, `/workspace/csrc/binding.cpp`, `/workspace/solution.py`, `/workspace/dev_bench.py`.

## Requirements
- Implement `forward(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, topk_cuboids: int = 8) -> torch.Tensor` in `/workspace/solution.py` backed by your compiled Ascend C extension (`bash build.sh`).
- Do NOT use PyTorch `matmul`/`bmm`/`softmax`/`topk`/`argsort`/`scaled_dot_product_attention` or `@` in `solution.py`.
- Accuracy: `atol=0.012, rtol=0.025`, and `rel_L2 <= 0.008` on all edge cases (single cuboid `M < topk`, exact zero-Q tie breaking, `M == topk`) and all Wan2.1 3D video shapes.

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
