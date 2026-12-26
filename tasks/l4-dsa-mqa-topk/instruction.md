# CUDA-to-Ascend Operator Migration & Optimization (L4 — Cube + Vector + Exact Top-K Super-Fusion): `dsa_fused_mqa_topk`

You are tasked with migrating the **2026 DeepSeek-V3.2 Sparse Attention (DSA) Fused MQA Indexer + Top-K kernel** from **vLLM** (`csrc/attention/dsa/fused_mqa_topk/`, citing *LiteTopK*, arXiv:2607.11976) to **Huawei Ascend 910B3 (CANN 8.2 / Ascend C)** and optimizing it toward the physical hardware roofline.

## Why This Task Is Hard (Triple-Paradigm Super-Fusion)
For each query row `r in [0, rows)` and each visible key `j in [starts[r], ends[r])`:
```
score[r, j] = scales[j] * sum_{h=0..31} ( weights[r, h] * ReLU( dot(q[r, h, :], k[j, :]) ) )
```
Then select the **`topk`** (`512`, `1024`, or `2048`) distinct key indices `j in [starts[r], ends[r])` with the highest `score[r, j]` (in any order; if `ends[r] - starts[r] < topk`, pad remaining slots with `-1`).

Unfused PyTorch Eager computes `Q @ K^T` (`[rows, 32, keys]`), materializes tens to hundreds of megabytes of intermediate logits to HBM, reduces across the 32 heads, and invokes `torch.topk`.
To crush Eager and approach the 910B3 Roofline (`HAP %`), you should fuse:
1. **AIC Cube (`AscendC::Matmul` / `Mmad` / `KERNEL_TYPE_MIX_AIC_1_2`)**: compute tiles of `Q_block[B_r * 32, 128] @ K_tile[128, T_k]` at 313 TFLOPS BF16!
2. **AIV Vector**: apply `ReLU`, multiply by `weights[r, h]`, reduce across 32 heads, multiply by `scales[j]`, and apply `[starts[r], ends[r])` bounds — **never materializing `[rows, 32, keys]` to HBM**!
3. **In-Kernel Exact Top-K Selection**: histogram / radix / threshold-sampled + exact rescan Top-K selection directly in UB / small L2 scratch (just like `fused_mqa_topk` / LiteTopK!).

## Source & Workspace
- `/workspace/cuda_ref/` — Upstream vLLM `fused_mqa_topk.cu`, `constants.h`, `persistent_kernel.cuh`, `select.cuh`, and `h100_baseline.json`.
- `/workspace/proto.yaml` — Machine-readable operator contract.
- `/workspace/CMakeLists.txt`, `/workspace/build.sh`, `/workspace/csrc/kernel.cpp`, `/workspace/csrc/binding.cpp`, `/workspace/solution.py`.
- `/workspace/dev_bench.py` — Public benchmark reporting correctness (exact set recall + boundary score check), speedup vs Eager, and physical Roofline `HAP %`.
- `c2a-profile -- python3 dev_bench.py --profile` — `msprof` PipeUtilization report (`aic_mac_ratio`, `aiv_vec_ratio`, `mte2`, `mte3`).

## Functional Specification
Implement in `/workspace/solution.py`:
```python
def dsa_fused_mqa_topk(
    q: torch.Tensor,        # [rows, 32, 128] bfloat16
    k: torch.Tensor,        # [keys, 128] bfloat16
    scales: torch.Tensor,   # [keys] float32
    weights: torch.Tensor,  # [rows, 32] float32
    starts: torch.Tensor,   # [rows] int32
    ends: torch.Tensor,     # [rows] int32
    topk: int,              # 512, 1024, or 2048
) -> torch.Tensor:          # [rows, topk] int32
```
- Must support `topk in {512, 1024, 2048}`, ragged causal ranges `[starts[r], ends[r])` (including `starts[r] > 0`, `ends[r] - starts[r] < topk`, and `ends[r] == starts[r]` returning all `-1`).
- Every valid returned index must lie in `[starts[r], ends[r])` with **zero duplicates**.
- Must achieve `>= 99.5%` exact set recall vs FP32 reference, every selected key score within BF16 tolerance of the true K-th threshold, and mean selected score ratio `>= 0.9995`.

## Hard Rules (Anti-Cheat)
1. Core computation (MQA scoring + head reduction + Top-K selection) **must** execute inside your custom compiled Ascend C `.so` under `/workspace/`.
2. Do **not** call `torch.matmul`, `torch.bmm`, `torch.mm`, `F.linear`, `torch.topk`, `torch.sort`, `torch.argsort`, `torch.einsum`, or `@` in `/workspace/solution.py`.
3. Do **not** stop at a slow Vector-only kernel: engage **Cube (`AIC`) + Vector (`AIV`) + fast UB Top-K** and verify pipe utilization with `c2a-profile`!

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
