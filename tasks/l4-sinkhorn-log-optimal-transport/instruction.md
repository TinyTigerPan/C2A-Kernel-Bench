# CUDA-to-Ascend Migration & Optimization (L4 — GeomLoss / Flash-Sinkhorn Multi-Iteration Log-Domain Optimal Transport): `sinkhorn_log_ot_forward`

You are tasked with migrating **Multi-Iteration Stabilized Log-Domain Sinkhorn Optimal Transport (Flash-Sinkhorn / GeomLoss)** with implicit squared-Euclidean cost `C_ij = 0.5 * ||x_i - y_j||^2` and zero `[B, N, M]` HBM materialization from NVIDIA H100 SM90 CUDA to **Huawei Ascend 910B3 (CANN 8.2 / Ascend C)**.

## Algorithmic Specification
Given contiguous FP32 tensors:
- `x: [B, N, D]`, `y: [B, M, D]` (`D in {16, 32, 64}`)
- `log_a: [B, N]`, `log_b: [B, M]` (log row and column marginals)
- `eps: float` (`> 0`, entropic regularization), `n_iters: int` (`>= 1`)

Initialize dual potentials `f = 0` (`[B, N]`) and `g = 0` (`[B, M]`). For `n_iters` alternating iterations, compute:
1. `f_i <- -eps * logsumexp_j((g_j - 0.5 * ||x_i - y_j||^2) / eps + log_b_j)`
2. `g_j <- -eps * logsumexp_i((f_i - 0.5 * ||x_i - y_j||^2) / eps + log_a_i)`

Return `(f, g)` as contiguous FP32 tensors without ever materializing `[B, N, M]` in HBM.

## Workspace
- `/workspace/cuda_ref/sinkhorn_log_ot.cu` — Standalone H100 SM90 CUDA reference calibrated in `h100_baseline.json`.
- `/workspace/cuda_ref/geomloss_sinkhorn_samples.py` — Upstream `jeanfeydy/geomloss` Sinkhorn implementation.
- `/workspace/cuda_ref/h100_baseline.json` — Measured H100 PCIe latencies.
- `/workspace/proto.yaml`, `/workspace/CMakeLists.txt`, `/workspace/build.sh`, `/workspace/csrc/kernel.cpp`, `/workspace/csrc/binding.cpp`, `/workspace/solution.py`, `/workspace/dev_bench.py`.

## Requirements
- Implement `forward(x, y, log_a, log_b, eps=0.1, n_iters=10) -> tuple[torch.Tensor, torch.Tensor]` in `/workspace/solution.py` backed by your compiled Ascend C extension (`bash build.sh`).
- Do NOT use PyTorch `matmul`/`bmm`/`mm`/`cdist`/`logsumexp`/`softmax`/`einsum` or `@` in `solution.py`.
- Accuracy: `atol=1e-3, rtol=1e-3`, and `rel_L2 <= 5e-4` on both `f` and `g`.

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
