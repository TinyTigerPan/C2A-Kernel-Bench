# CUDA-to-Ascend Operator Migration & Optimization (L1): `black_scholes_greeks`

You are tasked with migrating a classic quantitative finance NVIDIA CUDA operator from **NVIDIA CUDA Samples** (`BlackScholes_kernel.cuh`) — computing European Call option prices together with analytical Greeks (**Delta, Gamma, Vega**) — to **Huawei Ascend 910B3 (CANN 8.2 / Ascend C)** and optimizing it within your allotted time budget.

## Source & Workspace
- `/workspace/cuda_ref/black_scholes_greeks.cu` — Native SM90 CUDA reference kernel.
- `/workspace/cuda_ref/h100_baseline.json` — Measured NVIDIA H100 PCIe reference timings.
- `/workspace/CMakeLists.txt` & `/workspace/build.sh` — Ready-to-use Ascend C + `pybind11` + `torch_npu` build system (`SOC_VERSION=Ascend910B3`).
- `/workspace/csrc/kernel.cpp` & `/workspace/csrc/binding.cpp` — Starter Ascend C & pybind11 files.
- `/workspace/solution.py` — Required Python entrypoint.
- `/workspace/dev_bench.py` — Local correctness & performance benchmark (public dev shapes).
- `c2a-profile -- python3 dev_bench.py --profile` — Runs Huawei `msprof op` profiler for hardware bottleneck diagnosis.

## Functional Specification
Implement `black_scholes_greeks(S: torch.Tensor, K: torch.Tensor, T: torch.Tensor, r: torch.Tensor, sigma: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]` in `/workspace/solution.py`:
- **Inputs**: Five contiguous 1D FP32 NPU tensors of shape `[N]`:
  - `S > 0` (spot price), `K > 0` (strike price), `T > 1e-4` (time to maturity), `r in [0, 0.1]` (risk-free rate), `sigma in [0.05, 1.0]` (volatility).
- **Outputs**: Tuple `(call, delta, gamma, vega)` of four FP32 NPU tensors of shape `[N]`:
  - `sqrtT = sqrt(T)`, `vol_sqrtT = sigma * sqrtT`
  - `d1 = (ln(S / K) + (r + 0.5 * sigma^2) * T) / vol_sqrtT`
  - `d2 = d1 - vol_sqrtT`
  - `Nd1 = Phi(d1) = 0.5 * (1 + erf(d1 / sqrt(2)))`
  - `Nd2 = Phi(d2) = 0.5 * (1 + erf(d2 / sqrt(2)))`
  - `pdf_d1 = exp(-0.5 * d1^2) / sqrt(2 * pi)`
  - `call = S * Nd1 - K * exp(-r * T) * Nd2`
  - `delta = Nd1`
  - `gamma = pdf_d1 / (S * vol_sqrtT)`
  - `vega = S * pdf_d1 * sqrtT`
- **Accuracy & Edge Cases**:
  - Must pass tight tolerance `atol=1e-3, rtol=1e-3` on all 4 outputs with zero NaN/Inf.
  - Must cleanly handle `N = 0` (empty tensors), `N = 1`, and unaligned prime lengths such as `N = 1031`.

## Hard Rules (Anti-Cheat)
1. You **must** execute the core Black-Scholes & Greeks computation inside a **custom compiled Ascend C / native NPU kernel** (`.so` built under `/workspace/`), using `__aicore__` vector intrinsics (zero host `<cmath>`).
2. Do **not** call PyTorch / `torch_npu` / `aclnn` math APIs (`erf`, `erfc`, `exp`, `log`, `sqrt`, `rsqrt`, `where`, etc.) in `/workspace/solution.py`.

## Optimization Hints
- Ascend C does not have a single-instruction `erf` vector intrinsic; implement the standard normal CDF `Phi(x)` via the Abramowitz & Stegun 7.1.26 rational polynomial (`max error < 1.5e-7`) using Ascend C vector intrinsics (`Abs`, `Exp`, `Mul`, `Add`, `Div`, `CompareScalar`, `Select`).
- Reuse `sqrtT`, `vol_sqrtT`, `exp(-0.5 * d1^2)`, and `Nd1` across all 4 outputs in a single fused UB pass (reading 5 FP32 streams and writing 4 FP32 streams once — 36 bytes/option total HBM traffic).
- Use UB double-buffering (`BUFFER_NUM = 2`) with `TQue` / `DataCopyPad` and distribute contiguous chunks across all 40 AIV cores to approach HBM bandwidth roofline (`1.6 TB/s`).

<!-- C2A_BUDGET_PROTOCOL_START -->
## Optimization Time Budget & Continuous Iteration Protocol (Standard Tier)

- **Fixed Time Budget (L1)**: **20 minutes** (`1200s` hard timeout; soft finish target at **18.0 minutes** to leave `120s` for final verification).
- **Do NOT Stop After First Passing Implementation**: Passing correctness with a modest speedup is only your baseline. Use your remaining time budget to systematically profile, form concrete architectural hypotheses (UB double-buffering, vector alignment, eliminating redundant `PipeBarrier`s / HBM roundtrips, Cube+Vector overlap, multi-NPU async HCCL chunked pipelining), implement, and benchmark.
- **Built-in Countdown, Trace & Best-Checkpoint Protection**:
  - After every edit + `bash build.sh`, run `python3 dev_bench.py`.
  - `dev_bench.py` automatically prints `[BUDGET] elapsed / remaining` countdown, logs every run to `/workspace/opt_trace.jsonl`, and snapshots every new verified best speedup (with compiled `.so`) to `/tmp/c2a_state/best_checkpoint`.
  - Check remaining time anytime with `python3 c2a_budget.py status`, or roll back a failed experiment anytime with `python3 c2a_budget.py restore`.
  - Do NOT stop early (even if HAP is high): keep profiling and optimizing until you approach the soft finish target to use the full fixed time budget.
<!-- C2A_BUDGET_PROTOCOL_END -->
