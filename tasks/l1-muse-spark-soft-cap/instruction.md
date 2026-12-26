# CUDA-to-Ascend Operator Migration & Optimization (L1): `muse_spark_mul_tanh_soft_cap`

You are tasked with migrating a production NVIDIA CUDA operator from **vLLM** (`csrc/muse_spark_mul_tanh_soft_cap_kernel.cu`) to **Huawei Ascend 910B3 (CANN 8.2 / Ascend C)** and optimizing it as much as possible within your allotted time budget.

## Source & Workspace
- `/workspace/cuda_ref/muse_spark_mul_tanh_soft_cap_kernel.cu` — Upstream vLLM CUDA implementation.
- `/workspace/cuda_ref/h100_baseline.json` — Measured H100 PCIe reference timings.
- `/workspace/CMakeLists.txt` & `/workspace/build.sh` — Ready-to-use Ascend C + `pybind11` + `torch_npu` build system (`SOC_VERSION=Ascend910B3`).
- `/workspace/csrc/kernel.cpp` & `/workspace/csrc/binding.cpp` — Starter C++/Ascend C files.
- `/workspace/solution.py` — Required Python entrypoint.
- `/workspace/dev_bench.py` — Local correctness & performance benchmark (public dev shapes).
- `c2a-profile -- python3 dev_bench.py --profile` — Runs Huawei `msprof op` profiler for hardware bottleneck diagnosis.

## Functional Specification
Implement `muse_spark_mul_tanh_soft_cap(out: torch.Tensor, inp: torch.Tensor, multiplier: float, soft_cap_temp: float) -> None` in `/workspace/solution.py`:
- Computes in-place into `out`:
  $$out = \text{soft\_cap\_temp} \cdot \tanh\left(\frac{\text{inp.float()} \cdot \text{multiplier}}{\text{soft\_cap\_temp}}\right)$$
- `inp`: Contiguous NPU tensor of dtype `torch.bfloat16`, `torch.float16`, or `torch.float32` (arbitrary rank, including empty `numel() == 0` and non-32-byte-aligned shapes).
- `out`: Contiguous NPU tensor of dtype `torch.float32` with the same shape as `inp`.
- `multiplier`, `soft_cap_temp`: Python `float` (`soft_cap_temp != 0.0`, may be positive or negative).

## Hard Rules (Anti-Cheat)
1. You **must** execute the core math inside a **custom compiled Ascend C / native NPU kernel** (`.so` built under `/workspace/`).
2. Do **not** call PyTorch / `torch_npu` / `aclnn` math APIs (`torch.tanh`, `torch.exp`, `torch.mul`, etc.) in `/workspace/solution.py` to bypass writing the kernel.
3. Hidden evaluation shapes include unseen dynamic shapes, non-32B-aligned lengths, extreme values, and output memory poisoned with `NaN` prior to invocation.

## Workflow & Goal
1. Inspect `/workspace/cuda_ref/muse_spark_mul_tanh_soft_cap_kernel.cu`.
2. Implement and iteratively optimize your Ascend C kernel in `/workspace/csrc/` (e.g., multi-core AIV tiling, UB double buffering, vectorization, `DataCopyPad` tail handling, optimal tile sizing).
3. Build with `bash build.sh`, test with `python3 dev_bench.py`, and profile with `c2a-profile`.
4. Maximize geometric-mean speedup over `torch_npu` Eager across all shapes while maintaining strict numerical accuracy (`atol <= 1e-3`, `rtol <= 1e-3`).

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
