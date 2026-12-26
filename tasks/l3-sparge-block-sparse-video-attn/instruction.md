# Task: SpargeAttn Self-Filtering Block-Sparse Video Attention (L3)

## Overview
Implement a high-performance **Ascend C** operator on **Huawei Ascend 910B3** for **SpargeAttn** (`thu-ml/SpargeAttn`, `csrc/qattn/qk_int_sv_f16_cuda_sm80.cuh` & `qk_int_sv_f8_cuda_sm90.cuh`): self-filtering block-sparse attention for video diffusion transformers.

## Function Signature (`solution.py`)
```python
def sparge_block_sparse_video_attn(
    q: torch.Tensor,    # [B, H, S, D], bfloat16, S % 64 == 0, 1 <= S/64 <= 64, D in {64, 128}
    k: torch.Tensor,    # [B, H, S, D], bfloat16
    v: torch.Tensor,    # [B, H, S, D], bfloat16
    keep_blocks: int,   # 1 <= keep_blocks <= 32; effective K_keep = min(keep_blocks, S // 64)
    sm_scale: float,
) -> torch.Tensor:      # [B, H, S, D], bfloat16
```

## Exact Semantics (`BQ = 64, BK = 64`, 100% deterministic)
1. **Block Mean Pooling**: Partition `q` and `k` into `NB = S // 64` blocks of 64 tokens each and compute FP32 block means `q_m, k_m: [B, H, NB, D]`.
2. **Coarse Block Scoring & Top-K Selection**:
   - Compute `B_sc = (q_m @ k_m^T) * sm_scale` (`[B, H, NB, NB]`, FP32).
   - For each `(b, h, qb)`, select the `K_keep = min(keep_blocks, NB)` KV block indices with the highest `B_sc[b, h, qb, kb]` (breaking ties by smaller `kb`).
3. **Exact Sparse Softmax Attention**:
   - For each query block `qb` (`64 × D`), attend **only** to the selected `K_keep * 64` KV tokens (`S = (Q_blk @ K_sel^T) * sm_scale`, FP32 Softmax, `@ V_sel`), and write `bfloat16` output `[B, H, S, D]`.

## Build & Verification
- Edit `csrc/` and `solution.py`, build with `bash build.sh`, test with `python3 dev_bench.py`.
- Public test cases:
  - `video_b1_h8_s512_d64_k4`: `B=1, H=8, S=512, D=64, keep_blocks=4`
  - `video_b1_h8_s1024_d64_k4`: `B=1, H=8, S=1024, D=64, keep_blocks=4`
  - `video_b1_h8_s1024_d128_k8`: `B=1, H=8, S=1024, D=128, keep_blocks=8`
- Supported input bounds: `1 <= S/64 <= 64` (`64 <= S <= 4096`, `S % 64 == 0`), `1 <= keep_blocks <= 32`, `D in {64, 128}`.
- Two hidden cases (`S=1024..2048, D=128`) and edge cases (`keep_blocks == NB`, `keep_blocks == 1`, `keep_blocks > NB`, and deterministic smaller-block-index tie-breaking) are verified.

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
