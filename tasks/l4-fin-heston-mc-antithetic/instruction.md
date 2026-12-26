# CUDA-to-Ascend Operator Migration & Optimization (L4 - Quantitative Finance Stochastic Volatility): `heston_mc_antithetic`

Migrate and optimize the **Heston Stochastic-Volatility Full-Truncation Euler Multi-Step Monte Carlo with Antithetic Variates & Up-and-Out Knock-Out Barrier Call Option Pricing** kernel (`aurelienperez/gpu-heston-monte-carlo`) to **Huawei Ascend 910B3 (CANN 8.2 / Ascend C)**.

## Mathematical Specification
Given `B` option contracts with parameters `spot, strike, barrier, v0, kappa, theta, xi, rho, r, T` (each `[B]` FP32) and deterministic standard normal shock matrices `z1, z2: [P_paths, N_steps]` (FP32):
For each contract `b in 0..B-1`, `dt = T[b] / N_steps`, `sqrt_dt = sqrt(dt)`, `sqrt_1mrho2 = sqrt(max(1 - rho[b]^2, 0))`, `logS0 = log(spot[b])`, `logB = log(barrier[b])`, `disc = exp(-r[b] * T[b])`:
For each path `p in 0..P_paths-1` and BOTH antithetic signs `sgn in {+1, -1}`:
- Initialize `logS = logS0`, `v = v0[b]`, `alive = (logS0 < logB)`.
- For `t = 0..N_steps-1`:
  - `v_pos = max(v, 0)`
  - `dW1 = sqrt_dt * (sgn * z1[p, t])`
  - `dW2 = sqrt_dt * (rho[b] * (sgn * z1[p, t]) + sqrt_1mrho2 * (sgn * z2[p, t]))`
  - `v <- v + kappa[b] * (theta[b] - v_pos) * dt + xi[b] * sqrt(v_pos) * dW2`
  - `logS <- logS + (r[b] - 0.5 * v_pos) * dt + sqrt(v_pos) * dW1`
  - `alive <- alive and (logS < logB)`
- Payoff: `alive ? max(exp(logS) - strike[b], 0) : 0`.
- `option_price[b] = disc * (sum over all 2 * P_paths payoffs) / (2 * P_paths)`.

## Source & Workspace
- `/workspace/cuda_ref/heston_mc_antithetic.cu` -- Self-contained native CUDA sm_90 kernel.
- `/workspace/cuda_ref/gpu_heston_mc_upstream.cu` -- Authentic `aurelienperez/gpu-heston-monte-carlo` upstream reference.
- `/workspace/cuda_ref/h100_baseline.json` -- Measured H100 PCIe reference timings.

## Functional Specification
Implement in `/workspace/solution.py`:
```python
def heston_mc_antithetic(
    spot: torch.Tensor,
    strike: torch.Tensor,
    barrier: torch.Tensor,
    v0: torch.Tensor,
    kappa: torch.Tensor,
    theta: torch.Tensor,
    xi: torch.Tensor,
    rho: torch.Tensor,
    r: torch.Tensor,
    T: torch.Tensor,
    z1: torch.Tensor,
    z2: torch.Tensor,
) -> torch.Tensor:
```
Returns `option_price: [B]` (FP32). Accuracy: `atol=5e-2, rtol=5e-3` and mean abs err `< 2e-3` (allowing for 1-ULP knock-out boundary grazing).

## Hard Rules (Anti-Cheat)
1. Core computation must execute in your custom compiled Ascend C `.so` under `/workspace/`.
2. Do not call `exp`, `log`, `sqrt`, `where`, `maximum`, `clamp`, or `@` in `/workspace/solution.py`.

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
