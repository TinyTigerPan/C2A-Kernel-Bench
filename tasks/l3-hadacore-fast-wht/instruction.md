# CUDA-to-Ascend Operator Migration & Optimization (L3 — Fast Walsh-Hadamard Transform): `fast_walsh_hadamard_transform`

You are tasked with migrating the **HadaCore Fast Walsh-Hadamard Transform (WHT)** CUDA kernel from **vLLM** (`csrc/quantization/hadamard/hadacore/hadamard_transform_cuda.cu`, used for QuaRot / FP4 / MXFP4 online activation rotation) to **Huawei Ascend 910B3 (CANN 8.2 / Ascend C)** and optimizing it toward the `1.6 TB/s` HBM roofline.

## Mathematical Specification
Given `x: [M, N]` (`bfloat16`, contiguous) where $N \in \{256, 512, 1024, 2048, 4096\}$ is a power of 2, and optional `scale: float | None` (defaulting to $1 / \sqrt{N}$ when `None`):
1. Compute the exact unnormalized Sylvester Walsh-Hadamard Transform $y = H_N x$ in FP32 via $\log_2 N$ butterfly stages ($s = 1, 2, 4, \dots, N/2$):
   - For each pair $(i_0, i_1)$ separated by stride $s$ (where $(i_0 \& s) == 0$ and $i_1 = i_0 + s$):
     $$u' = u + v, \quad v' = u - v$$
2. Multiply by `scale` in FP32 and cast to `bfloat16` (`RoundMode::CAST_RINT`):
   $$\text{out}[m, n] = \text{bf16}(\text{scale} \cdot y[m, n])$$

## Why This Task Is Hard on Ascend 910B3
- A naive dense matrix multiplication $x H_N^T$ costs $O(M N^2)$ FLOPs and is banned by anti-cheat; the true WHT is $O(M N \log_2 N)$ and must execute completely inside Ascend C Unified Buffer (UB) with a **single HBM read and single HBM write** per row!
- Ascend 910B3 Vector units require **32-byte (8-float) alignment**, so sub-block butterfly stages ($s = 1, 2, 4$) cannot use direct contiguous `Add`/`Sub` — they require vector `Gather` permutations, block-transposes, or vectorized register/UB shuffles, while stages $s \ge 8$ (and especially $s \ge 64$) map to full-width 256-byte Vector SIMD!
- Pipelining multiple rows per core with MTE2/V/MTE3 double-buffering across 40 Vector cores pushes utilization toward the physical `1.6 TB/s` HBM ceiling.

## Source & Workspace
- `/workspace/cuda_ref/hadamard_transform_cuda.cu` — Upstream vLLM HadaCore CUDA kernel.
- `/workspace/cuda_ref/h100_baseline.json` — Measured H100 PCIe (`native_cuda_sm90`) reference timings.
- `/workspace/proto.yaml` — Machine-readable contract.
- `/workspace/CMakeLists.txt`, `/workspace/build.sh`, `/workspace/solution.py`, `/workspace/dev_bench.py`.

## Functional Specification
Implement in `/workspace/solution.py`:
```python
def fast_walsh_hadamard_transform(x: torch.Tensor, scale: float | None = None) -> torch.Tensor:
```
- Must handle `M == 0`, arbitrary `M` (including non-multiples of 40 like `1, 7, 33`), `N in {256, 512, 1024, 2048, 4096}`, and both `scale=None` and custom float `scale`.
- Accuracy: `atol=3e-2, rtol=3e-2` in FP32 against exact FP32 butterfly WHT reference.

## Hard Rules (Anti-Cheat)
1. Core computation **must** execute inside your custom compiled Ascend C `.so` under `/workspace/`.
2. Do **not** construct dense $N \times N$ Hadamard matrices or call `matmul`, `mm`, `bmm`, `linear`, `einsum`, `kron`, `fft`, `rfft`, or `@` in `/workspace/solution.py`.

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
