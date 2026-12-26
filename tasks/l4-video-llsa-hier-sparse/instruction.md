# CUDA/Triton-to-Ascend Migration & Optimization (L4 — Unconventional 2-Level Hierarchical Sparse Video Attention): `video_llsa_forward`

You are tasked with migrating **Two-Level Log-Linear Sparse Attention (Video LLSA v2)** for Wan2.1-T2V-1.3B video diffusion activations from NVIDIA H100 (where the reference 5-kernel Triton + inline-PTX implementation in `/workspace/cuda_ref/attention_triton_h100.py` achieves **26.5x** over PyTorch Eager) to **Huawei Ascend 910B3 (CANN 8.2 / Ascend C)**.

## Why This Task Is Hard (Non-Standard Multi-Stage Hierarchical Routing + 3-Scale Softmax)
Standard NPU/GPU libraries (`aclnn`, `FlashAttention`) have **no built-in primitive** for LLSA. You must fuse all 5 algorithmic stages into custom Ascend C kernels:
1. **Two-Level Recursive Arithmetic Mean Pooling (`BLOCK = 16`)**:
   - Level-1 (`Q1, K1, V1`): average each group of up to `16` valid tokens (tail block averages `N - m1 * 16` valid tokens).
   - Level-2 (`Q2, K2, V2`): average each group of up to `16` valid Level-1 blocks (tail block averages `M1 - m2 * 16` valid Level-1 vectors — unweighted arithmetic mean of Level-1 vectors!).
2. **Level-2 Parent Routing (FP32, Stable Tie-Breaking)**:
   - For each Level-2 query block `q2_idx`, score all `M2` Level-2 keys by FP32 dot product `dot(Q2[q2_idx], K2[k2])`.
   - Select up to `TOPK = 8` parents with **highest score, breaking ties by smaller global key ID**!
3. **Level-1 Child Routing (FP32, Stable Tie-Breaking)**:
   - For each Level-1 query block `q1_idx` (with parent `q2_idx = q1_idx // 16`), form the candidate set `mids`: all valid Level-1 children `[p*16, min((p+1)*16, M1))` of the selected parents `p` (at most `8 * 16 = 128` candidates).
   - Score each candidate by FP32 dot product `dot(Q1[q1_idx], K1[m1])` and select up to `TOPK = 8` fine blocks, **breaking ties by smaller global Level-1 ID**!
4. **Unified 3-Level Mass-Weighted Softmax Attention (`scale = 1 / sqrt(D)`)**:
   - For each raw query token in Level-1 block `q1_idx`, attend in **one unified Softmax** over three independent sets:
     - **Fine**: all valid raw tokens of the selected `<= 8` Level-1 blocks (`<= 128` tokens, mass weight = `1`, `log_w = 0`).
     - **Mid**: all `<= 128` Level-1 tokens in `mids` (mass weight = `min(16, N - m1 * 16)`).
     - **Top**: all `M2` Level-2 tokens (mass weight = `min(256, N - m2 * 256)`).
   - Add `log(mass_weight)` to each entry's scaled dot-product logit before Softmax; padding contributes zero; every level contributes independently.

**Ascend 910B3 Optimization Opportunities**:
- Eliminate PyTorch host routing/sorting/concatenation completely and pack intermediate workspace into a single reusable NPU buffer.
- Share the upper-context (`Mid + Top`) KV loads across `BQ = 64` (4 Level-1 query blocks sharing the same Level-2 parent!) — just like `video_llsa_context` in the H100 reference!
- Engage **AIC Cube (`AscendC::Matmul` / `Mmad` / `KERNEL_TYPE_MIX_AIC_1_2`)** for the `Q @ K^T` and `P @ V` blocks while preserving strict accuracy (`atol=0.012, rtol=0.025, rel_L2 <= 0.008`) — e.g., using FP32 routing + BF16 hi/lo splitting or FP32 accumulator handoff!

## Source & Workspace
- `/workspace/cuda_ref/attention_triton_h100.py` — Optimal 26.5x H100 5-kernel Triton + inline PTX reference implementation.
- `/workspace/cuda_ref/oracle_spec.py` & `/workspace/cuda_ref/eager_starter.py` — Executable FP64/FP32 mathematical specification.
- `/workspace/cuda_ref/h100_baseline.json` — Measured H100 PCIe reference timings on all 6 Wan2.1 shapes.
- `/workspace/proto.yaml`, `/workspace/CMakeLists.txt`, `/workspace/build.sh`, `/workspace/csrc/kernel.cpp`, `/workspace/csrc/binding.cpp`, `/workspace/solution.py`, `/workspace/dev_bench.py`.
- `c2a-profile -- python3 dev_bench.py --profile` — `msprof` PipeUtilization report.

## Functional Specification
Implement `forward(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor` in `/workspace/solution.py`:
- Inputs & output: contiguous BF16 `[B, H, N, 128]`.
- Must handle arbitrary `N` including irregular tails (`N = 257`), exact all-zero tie-breaking (`N = 2305` with `q = 0`), short sequences (`N <= 16`, `N = 64`), and all 6 Wan2.1 video lengths (`N = 720, 2240, 4032, 4480, 7616, 12480`).
- Verifier checks `atol=0.012, rtol=0.025` AND `rel_L2 <= 0.008`, plus head-permutation and V-sign-flip invariance!

## Hard Rules (Anti-Cheat)
1. Core computation (pooling, hierarchical routing, and 3-level sparse attention) **must** execute inside your custom compiled Ascend C `.so` under `/workspace/`.
2. Do **not** call `torch.matmul`, `torch.bmm`, `torch.mm`, `F.scaled_dot_product_attention`, `torch.softmax`, `F.softmax`, `torch.topk`, `torch.argsort`, `torch.sort`, or `@` in `/workspace/solution.py`.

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
