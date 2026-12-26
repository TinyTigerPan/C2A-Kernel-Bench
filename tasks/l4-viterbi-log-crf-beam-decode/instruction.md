# CUDA-to-Ascend Operator Migration & Optimization (L4 — Nanopore CRF Viterbi Decoding & Traceback): `viterbi_log_crf_decode`

You are tasked with migrating a **Nanopore DNA Basecalling / ASR Log-Space Linear-Chain Sparse-Transition CRF Viterbi Decoder** (modeled after `nanoporetech/dorado` 4-mer / 5-mer shift-register CRF trellis) to **Huawei Ascend 910B3 (CANN 8.2 / Ascend C)**.

## Mathematical Specification
Given `trans_scores: [B, T, S, 4]` (FP32, `S in {256, 1024}` states, `K = 4` outgoing transitions per state) and `init_scores: [B, S]` (FP32):

- **Shift-Register Trellis Topology**:
  From state `s in [0, S)` emitting DNA base `b in {0, 1, 2, 3}`, the deterministic next state is:
  ```
  next_s = ((s << 2) | b) & (S - 1)
  ```
  Equivalently, every destination state `d in [0, S)` has emitted base `b = d & 3` and exactly 4 predecessors `p_r = (d >> 2) + r * (S >> 2)` for `r in {0, 1, 2, 3}` (in strictly ascending order `p_0 < p_1 < p_2 < p_3`).
- **Forward Viterbi Max-Plus DP** (`t = 0 .. T - 1`):
  - `score[0, s] = init_scores[batch, s]`
  - `score[t + 1, d] = max_{r in 0..3} (score[t, p_r] + trans_scores[batch, t, p_r, d & 3])`
  - `backptr[t, d] = argmax_{r in 0..3} (...)`, breaking ties in favor of the **smaller predecessor state** (`smaller r`).
- **Termination & Backpointer Traceback**:
  - `best_s = argmax_{s in 0..S-1} score[T, s]` (breaking ties by smaller `s`), `best_score[batch] = score[T, best_s]`.
  - For `t = T - 1` down to `0`: emit `best_path[batch, t] = best_s & 3` and step back `best_s = (best_s >> 2) + backptr[t, best_s] * (S >> 2)`.

## Why This Task Is Hard
PyTorch eager must execute a `T`-step sequential Python loop (`T = 256..512`), paying hundreds of kernel-launch overheads and round-tripping intermediate DP states to HBM on every timestep. A single fused Ascend C kernel keeps the entire `S`-state DP vector in UB (`1–4 KB`), vectorizes the 4-way pull max-plus update across all `S` states simultaneously, and performs the exact traceback on-device!

## Source & Workspace
- `/workspace/cuda_ref/` — Upstream Dorado `upstream_CUDADecoder.cpp`, `upstream_dorado_basecall_decode_beam_search.cpp`, standalone SM90 CUDA reference `viterbi_log_crf.cu`, and `h100_baseline.json`.
- `/workspace/proto.yaml`, `/workspace/CMakeLists.txt`, `/workspace/build.sh`, `/workspace/csrc/`, `/workspace/solution.py`, `/workspace/dev_bench.py`.

## Hard Rules (Anti-Cheat)
1. Forward Viterbi DP and backpointer traceback **must** execute inside your custom compiled Ascend C `.so` under `/workspace/`.
2. Do **not** call `torch.max`, `torch.amax`, `torch.argmax`, `torch.topk`, or `torch.gather` in `/workspace/solution.py`.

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
