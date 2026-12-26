# CUDA-to-Ascend Operator Migration & Optimization (L4 - EDA VLSI Placement): `dreamplace_electric_field`

Migrate and optimize the **DREAMPlace Weighted-Average (WA) Wirelength Analytical Gradient + 2D Rectangular Cell-to-Bin Density Spreading** kernels (`limbo018/DREAMPlace`) to **Huawei Ascend 910B3 (CANN 8.2 / Ascend C)**.

## Mathematical Specification
1. **Weighted-Average (WA) Wirelength Gradient** over `N_nets` nets in CSR format (`net_ptr: [N_nets+1]` int32, `net_weight: [N_nets]` fp32, `pin_x, pin_y: [P]` fp32, smoothing `gamma > 0`):
   For each net `n` with pins `p in [net_ptr[n], net_ptr[n+1])` and weight `w = net_weight[n]`:
   - If degree `<= 1`: `grad_x[p] = 0, grad_y[p] = 0`.
   - Else, for `x` (and identically `y`), let `x_max = max_p x_p`, `x_min = min_p x_p`, `inv_g = 1 / gamma`:
     `ep_p = exp((x_p - x_max) * inv_g)`, `S_p = sum_p ep_p`, `a_p = (sum_p x_p * ep_p) / S_p`,
     `em_p = exp((x_min - x_p) * inv_g)`, `S_m = sum_p em_p`, `b_m = (sum_p x_p * em_p) / S_m`,
     `grad_x[p] = w * ((ep_p / S_p) * (1 + (x_p - a_p) * inv_g) - (em_p / S_m) * (1 - (x_p - b_m) * inv_g))`.
2. **2D Cell-to-Bin Density Spreading** (`cell_x, cell_y, cell_w, cell_h: [N_cells]` fp32, `bin_w, bin_h: float`, `num_bins_x, num_bins_y: int`):
   For each bin `(by, bx)` occupying `[bx*bin_w, (bx+1)*bin_w] x [by*bin_h, (by+1)*bin_h]`, accumulate the exact rectangular overlap area with every cell `[cell_x[c], cell_x[c]+cell_w[c]] x [cell_y[c], cell_y[c]+cell_h[c]]` into `density_map[by, bx]`.

## Source & Workspace
- `/workspace/cuda_ref/dreamplace_electric_field.cu` -- Self-contained native CUDA sm_90 kernel.
- `/workspace/cuda_ref/dreamplace_wa_wirelength_kernel.cu`, `dreamplace_density_map_kernel.cu` -- Authentic `limbo018/DREAMPlace` upstream kernels.
- `/workspace/cuda_ref/h100_baseline.json` -- Measured H100 PCIe reference timings.

## Functional Specification
Implement in `/workspace/solution.py`:
```python
def dreamplace_electric_field(
    pin_x: torch.Tensor,
    pin_y: torch.Tensor,
    net_ptr: torch.Tensor,
    net_weight: torch.Tensor,
    gamma: float,
    cell_x: torch.Tensor,
    cell_y: torch.Tensor,
    cell_w: torch.Tensor,
    cell_h: torch.Tensor,
    bin_w: float,
    bin_h: float,
    num_bins_x: int,
    num_bins_y: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
```
Returns `(grad_x, grad_y, density_map)`. Accuracy: `atol=1e-4, rtol=1e-4`.

### Input Constraints & Boundary Convention
- **Net degree**: Each net degree `net_ptr[n+1] - net_ptr[n]` must satisfy `0 <= deg <= 1024` (validated on host in `binding.cpp`).
- **Grid size**: `0 <= num_bins_x <= 2048` and `0 <= num_bins_y <= 2048` (validated on host in `binding.cpp`; tile rows when per-core bins exceed UB capacity).
- **FP32 bin bounds**: Compute bin upper edges as `(bx + 1) * bin_w` and `(by + 1) * bin_h` in FP32 (matching the shared boundary with the adjacent bin, rather than `bx * bin_w + bin_w`).

## Hard Rules (Anti-Cheat)
1. Core computation must execute in your custom compiled Ascend C `.so` under `/workspace/`.
2. Do not call `exp`, `scatter_reduce_`, `scatter_reduce`, `index_add_`, `index_add`, `scatter_add_`, `where`, or `@` in `/workspace/solution.py`.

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
