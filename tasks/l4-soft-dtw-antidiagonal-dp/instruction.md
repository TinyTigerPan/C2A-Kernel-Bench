# CUDA-to-Ascend Migration & Optimization (L4 — Differentiable Soft-DTW Anti-Diagonal Wavefront DP): `soft_dtw_antidiag_forward`

You are tasked with migrating **Batched Differentiable Soft-DTW (Dynamic Time Warping) Forward Anti-Diagonal Wavefront DP** (inspired by `Maghoumi/pytorch-softdtw-cuda`) from NVIDIA H100 SM90 CUDA to **Huawei Ascend 910B3 (CANN 8.2 / Ascend C)**.

## Algorithmic Specification
Given contiguous FP32 sequence batches `x: [B, N, D]`, `y: [B, M, D]` (`1 <= N <= 512`, `1 <= M <= 512`, `1 <= D <= 64`), and smoothing temperature `gamma > 0`:
1. Pairwise squared Euclidean cost: `D_ij = ||x_{b, i-1} - y_{b, j-1}||^2` for `1 <= i <= N`, `1 <= j <= M`.
2. Dynamic Programming boundary conditions:
   - `R[b, 0, 0] = 0.0`
   - `R[b, i, 0] = +inf` (`i >= 1`), `R[b, 0, j] = +inf` (`j >= 1`)
3. Stabilized Soft-Minimum Recurrence (`1 <= i <= N, 1 <= j <= M`):
   - `m = min(R[b, i-1, j], R[b, i, j-1], R[b, i-1, j-1])`
   - `softmin_gamma(a, b, c) = m - gamma * ln(exp((m - a)/gamma) + exp((m - b)/gamma) + exp((m - c)/gamma))`
   - `R[b, i, j] = D_ij + softmin_gamma(R[b, i-1, j], R[b, i, j-1], R[b, i-1, j-1])`
4. Output contiguous FP32 `sdtw: [B]` where `sdtw[b] = R[b, N, M]`.

## Ascend 910B3 Optimization Insights
- Cells along each anti-diagonal `i + j = p` (`p = 2 .. N + M`) are **100% data-independent**!
- Only 3 anti-diagonals (`p-2, p-1, p`) need to live in UB (`O(min(N, M))` scratch memory).
- Reversing `y` (`y_rev[t] = y[M - 1 - t]`) aligns both `x` and `y_rev` contiguously along every anti-diagonal so pairwise distance AND the `Min`/`Exp`/`Ln` softmin recurrence run in full-width Ascend C SIMD vectors!

## Workspace
- `/workspace/cuda_ref/soft_dtw_antidiag.cu` — Standalone H100 SM90 CUDA reference calibrated in `h100_baseline.json`.
- `/workspace/cuda_ref/soft_dtw_cuda.py` — Upstream `Maghoumi/pytorch-softdtw-cuda` implementation.
- `/workspace/cuda_ref/h100_baseline.json` — Measured H100 PCIe latencies.
- `/workspace/proto.yaml`, `/workspace/CMakeLists.txt`, `/workspace/build.sh`, `/workspace/csrc/kernel.cpp`, `/workspace/csrc/binding.cpp`, `/workspace/solution.py`, `/workspace/dev_bench.py`.

## Requirements
- Implement `forward(x: torch.Tensor, y: torch.Tensor, gamma: float = 1.0) -> torch.Tensor` in `/workspace/solution.py` backed by your compiled Ascend C extension (`bash build.sh`).
- Do NOT use PyTorch `cdist`/`logsumexp`/`softmax`/`matmul`/`bmm`/`einsum` or `@` in `solution.py`.
- Accuracy: `atol=1e-3, rtol=1e-3`, and `rel_L2 <= 5e-4`.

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
