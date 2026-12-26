# CUDA-to-Ascend Operator Migration & Optimization (L5 — 4-NPU Sequence-Parallel to Tensor-Parallel Fused Residual-Add + RMSNorm + Dynamic INT8 Quantization + Compressed AllGather): `tp4_layernorm_allgather_quant`

You are tasked with migrating and co-designing a **4-NPU Sequence-Parallel → Tensor-Parallel Fused Residual-Add + RMSNorm + Dynamic Per-Token Symmetric INT8 Quantization + Compressed INT8 AllGather** operator inspired by **vLLM** (`vllm-project/vllm`, `csrc/layernorm_quant_kernels.cu`) onto a **4x Huawei Ascend 910B3 full-mesh HCCS** node (CANN 8.2 / Ascend C / HCCL).

## Hardware Environment (4x Ascend 910B3 HCCS)
Inside this container, **4 physical Ascend 910B3 NPUs** (full-mesh HCCS interconnected, 1.6 TB/s HBM / 196 GB/s HCCS per NPU) are mounted as logical devices `npu:0..3`.
Your operator runs across all **`world_size = 4` ranks** in parallel (`torch.multiprocessing.spawn` with `hccl`).

## Mathematical Specification
On each rank `r in {0, 1, 2, 3}`:
- `x_local`: `[M_local, H]` BF16, contiguous — rank-local sequence-parallel hidden states.
- `residual_local`: `[M_local, H]` BF16, contiguous — rank-local sequence-parallel residual stream.
- `weight`: `[H]` BF16, contiguous — RMSNorm gamma weight (identical across all 4 ranks).
- `eps`: `float` (default `1e-6`).

Compute on each rank `r` (strictly out-of-place — do **not** mutate `x_local`, `residual_local`, or `weight`):
1. **Local Residual Update**:
   `x_res_local = (x_local.float() + residual_local.float()).to(torch.bfloat16)` (`[M_local, H]` BF16).
2. **Local RMSNorm**:
   `y = x_res_local.float() * rsqrt(mean(x_res_local.float()^2, dim=-1, keepdim=True) + eps) * weight.float()`.
3. **Dynamic Per-Row Symmetric INT8 Quantization**:
   - `scale_local = amax(|y|, dim=-1).clamp(min=1e-6) / 127.0` (`[M_local]` FP32).
   - `q_local = round(y / scale_local[:, None]).clamp(-127, 127).to(torch.int8)` (`[M_local, H]` INT8).
4. **Compressed INT8 + Scale AllGather across all 4 ranks** (halving HCCS traffic vs BF16 AllGather):
   - `q_full = AllGather(q_local)` (`[world * M_local, H]` INT8).
   - `scale_full = AllGather(scale_local)` (`[world * M_local]` FP32).
5. Return `(q_full, scale_full, x_res_local)` on each rank `r`.

## Why This Task Is Hard (L5 Memory-Bandwidth Fusion + Compressed HCCS Collective)
Naive PyTorch Eager launches ~12 separate HBM-bound vector kernels (`cast`, `add`, `cast`, `pow`, `mean`, `rsqrt`, `mul`, `mul`, `abs`, `amax`, `clamp`, `div`, `round`, `clamp`, `cast`) before executing two separate HCCL `AllGather` collectives.
To beat Eager and approach the 4-NPU Roofline (`HAP %`):
- **Fused Single-Load Ascend C `add_rmsnorm_int8_quant_kernel`**: preload `weight` once per AI Core into UB, compute residual addition, BF16 rounding, `sum_sq` reduction, `Rsqrt` (+ Newton-Raphson refinement), `absmax` reduction, and INT8 quantization inside UB without intermediate HBM roundtrips, with a safe tiled streaming fallback for large `H > 8192`.
- **Pipelined / Chunked Quantize + HCCS AllGather**: overlap local Ascend C quantization of row chunks with concurrent HCCL `AllGather` transfers across streams!

## Functional Specification
Implement in `/workspace/solution.py`:
```python
def tp4_layernorm_allgather_quant(
    x_local: torch.Tensor,
    residual_local: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    group=None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
```
- Must handle `M_local == 0`, small `M_local = 1, H = 128`, non-tile-multiple `M_local = 17, H = 1536`, all-zero rows (`x_local = 0, residual_local = 0`), varied `eps = 1e-5`, large `H = 10240`, and realistic LLM shapes `(16, 4096)` .. `(1024, 4096)`.
- Accuracy across all 4 ranks:
  - `x_res_local`: `atol=2e-2, rtol=2e-2`.
  - `scale_full`: `atol=1e-4, rtol=1e-4`.
  - `q_full`: `max(|q_op - q_ref|) <= 1`, `>= 99%` exact INT8 element match, and dequantized `q_full.float() * scale_full[:, None]` accurate within 1-LSB / `atol=3e-2, rtol=2e-2` (with mean abs error `< 1e-3`).

## Hard Rules (Anti-Cheat)
1. The fused Residual-Add + RMSNorm + Dynamic INT8 Quantization kernel **must** execute inside your compiled Ascend C `.so` under `/workspace/`.
2. Do **not** call `rms_norm`, `layer_norm`, `rsqrt`, `amax`, `round`, `clamp`, `mean`, `npu_rms_norm`, `npu_add_rms_norm`, `npu_add_rms_norm_cast`, `npu_dynamic_quant`, or `npu_quantize` in `/workspace/solution.py` or any helper `.py` file under `/workspace/`.
3. Collective communication may use `libhccl.so` in C++ or `torch.distributed` (`hccl`) in Python/C++.

<!-- C2A_BUDGET_PROTOCOL_START -->
## Optimization Time Budget & Continuous Iteration Protocol (Standard Tier)

- **Fixed Time Budget (L5)**: **120 minutes** (`7200s` hard timeout; soft finish target at **117.0 minutes** to leave `180s` for final verification).
- **Do NOT Stop After First Passing Implementation**: Passing correctness with a modest speedup is only your baseline. Use your remaining time budget to systematically profile, form concrete architectural hypotheses (UB double-buffering, vector alignment, eliminating redundant `PipeBarrier`s / HBM roundtrips, Cube+Vector overlap, multi-NPU async HCCL chunked pipelining), implement, and benchmark.
- **Built-in Countdown, Trace & Best-Checkpoint Protection**:
  - After every edit + `bash build.sh`, run `python3 dev_bench.py`.
  - `dev_bench.py` automatically prints `[BUDGET] elapsed / remaining` countdown, logs every run to `/workspace/opt_trace.jsonl`, and snapshots every new verified best speedup (with compiled `.so`) to `/tmp/c2a_state/best_checkpoint`.
  - Check remaining time anytime with `python3 c2a_budget.py status`, or roll back a failed experiment anytime with `python3 c2a_budget.py restore`.
  - Do NOT stop early (even if HAP is high): keep profiling and optimizing until you approach the soft finish target to use the full fixed time budget.
<!-- C2A_BUDGET_PROTOCOL_END -->
