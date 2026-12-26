# CUDA-to-Ascend Operator Migration & Optimization (L2): `fused_cross_entropy_zloss`

You are tasked with migrating a production large-vocabulary LLM training loss kernel from **Liger-Kernel** (`fused_cross_entropy.cu`) — computing **online tiled Cross-Entropy + Z-Loss** directly from BF16 logits without materializing FP32 `[M, V]` softmax probabilities in HBM — to **Huawei Ascend 910B3 (CANN 8.2 / Ascend C)** and optimizing it within your allotted time budget.

For modern LLMs (`V = 128256` in Llama-3, `V = 152064` in Qwen-2.5), materializing an FP32 `[M, V]` intermediate in PyTorch eager consumes gigabytes of HBM bandwidth. A fused online tiled kernel reads BF16 logits once per row and computes `lse` and `loss` entirely on-chip.

## Source & Workspace
- `/workspace/cuda_ref/fused_cross_entropy_zloss.cu` — Native SM90 CUDA reference kernel.
- `/workspace/cuda_ref/h100_baseline.json` — Measured NVIDIA H100 PCIe reference timings.
- `/workspace/CMakeLists.txt` & `/workspace/build.sh` — Ready-to-use Ascend C + `pybind11` + `torch_npu` build system (`SOC_VERSION=Ascend910B3`).
- `/workspace/csrc/kernel.cpp` & `/workspace/csrc/binding.cpp` — Starter Ascend C & pybind11 files.
- `/workspace/solution.py` — Required Python entrypoint.
- `/workspace/dev_bench.py` — Local correctness & performance benchmark (public dev shapes).
- `c2a-profile -- python3 dev_bench.py --profile` — Runs Huawei `msprof op` profiler for hardware bottleneck diagnosis.

## Functional Specification
Implement `fused_cross_entropy_zloss(logits: torch.Tensor, targets: torch.Tensor, z_loss_weight: float = 1e-4, ignore_index: int = -100) -> tuple[torch.Tensor, torch.Tensor]` in `/workspace/solution.py`:
- **Inputs**:
  - `logits`: `[M, V]` `torch.bfloat16` NPU tensor.
  - `targets`: `[M]` `torch.int64` NPU tensor.
  - `z_loss_weight`: Python `float` (default `1e-4`).
  - `ignore_index`: Python `int` (default `-100`).
- **Outputs**: Tuple `(loss, lse)` of two FP32 NPU tensors of shape `[M]`:
  - For each row `m in [0, M)`:
    - If `targets[m] == ignore_index`: `loss[m] = 0.0`, `lse[m] = 0.0` (exact zero).
    - Otherwise (`0 <= targets[m] < V`):
      - `lse[m] = log(sum_{v=0}^{V-1} exp(logits[m, v].float()))` (numerically stable online log-sum-exp in FP32).
      - `loss[m] = (lse[m] - logits[m, targets[m]].float()) + z_loss_weight * lse[m]^2`.
- **Accuracy & Edge Cases**:
  - Must pass `atol=1e-3, rtol=1e-3` on both `loss` and `lse` with exact `0.0` on `ignore_index` rows.
  - Must handle `M = 0`, `M = 1`, all `ignore_index`, mixed `ignore_index` (including custom `ignore_index`), large-magnitude shifted logits (no `exp` overflow), and unaligned prime vocabulary sizes (`V = 1003`).

## Hard Rules (Anti-Cheat)
1. You **must** execute the online log-sum-exp and cross-entropy + z-loss math inside a **custom compiled Ascend C / native NPU kernel** (`.so` built under `/workspace/`), using `__aicore__` intrinsics (zero host `<cmath>`).
2. Do **not** call PyTorch / `torch_npu` / `aclnn` softmax/loss APIs (`cross_entropy`, `log_softmax`, `softmax`, `logsumexp`, `nll_loss`, `exp`, `log`, `npu_cross_entropy`, etc.) in `/workspace/solution.py`.

## Optimization Hints
- Load `targets` into UB via `DataCopyPad` (never stale GM `GetValue()`).
- Tile along `V` (e.g., `TILE_V = 4096` or `8192`) so each row is streamed from HBM **exactly once** (online max + rescaled sum-of-exp), extracting `logits[m, targets[m]]` directly from UB when `targets[m]` falls inside the active tile!
- Partition rows in contiguous 8-row-aligned chunks across all 40 AIV cores so output writes (`loss`, `lse`) have zero cross-core false sharing.
- Use UB double-buffering (`BUFFER_NUM = 2`) with `TQue` to overlap MTE2 BF16 loads with Vector `Cast`/`ReduceMax`/`Exp`/`ReduceSum`.

<!-- C2A_BUDGET_PROTOCOL_START -->
## Optimization Time Budget & Continuous Iteration Protocol (Standard Tier)

- **Fixed Time Budget (L2)**: **30 minutes** (`1800s` hard timeout; soft finish target at **28.0 minutes** to leave `120s` for final verification).
- **Do NOT Stop After First Passing Implementation**: Passing correctness with a modest speedup is only your baseline. Use your remaining time budget to systematically profile, form concrete architectural hypotheses (UB double-buffering, vector alignment, eliminating redundant `PipeBarrier`s / HBM roundtrips, Cube+Vector overlap, multi-NPU async HCCL chunked pipelining), implement, and benchmark.
- **Built-in Countdown, Trace & Best-Checkpoint Protection**:
  - After every edit + `bash build.sh`, run `python3 dev_bench.py`.
  - `dev_bench.py` automatically prints `[BUDGET] elapsed / remaining` countdown, logs every run to `/workspace/opt_trace.jsonl`, and snapshots every new verified best speedup (with compiled `.so`) to `/tmp/c2a_state/best_checkpoint`.
  - Check remaining time anytime with `python3 c2a_budget.py status`, or roll back a failed experiment anytime with `python3 c2a_budget.py restore`.
  - Do NOT stop early (even if HAP is high): keep profiling and optimizing until you approach the soft finish target to use the full fixed time budget.
<!-- C2A_BUDGET_PROTOCOL_END -->
