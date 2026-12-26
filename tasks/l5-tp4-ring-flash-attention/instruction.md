# CUDA-to-Ascend Operator Migration & Optimization (L5 — 4-NPU Ring FlashAttention): `tp4_ring_flash_attention`

You are tasked with migrating and co-designing a **4-NPU Non-Causal Ring FlashAttention** operator inspired by **zhuzilin/ring-flash-attention** onto a **4x Huawei Ascend 910B3 full-mesh HCCS** node (CANN 8.2 / Ascend C / HCCL).

## Hardware Environment (4x Ascend 910B3 HCCS)
Inside this container, **4 physical Ascend 910B3 NPUs** (full-mesh HCCS interconnected, 196 GB/s per NPU HCCS, 1.6 TB/s HBM, 313 TFLOPS BF16 Cube per NPU) are mounted as logical devices `npu:0`, `npu:1`, `npu:2`, `npu:3`.
Your operator runs across all **`world_size = 4` ranks** in parallel (`torch.multiprocessing.spawn` with `hccl`).

## Mathematical Specification
On each rank `r in {0, 1, 2, 3}`:
- `q_local`: `[B, H, S_local, D]` BF16, contiguous (`D = 64` or `128`, `H = 8/16`, `S_local = 128..512`).
- `k_local`: `[B, H, S_local, D]` BF16, contiguous — rank `r`'s local key sequence shard.
- `v_local`: `[B, H, S_local, D]` BF16, contiguous — rank `r`'s local value sequence shard.
- `sm_scale`: float (default `1.0 / sqrt(D)` if `None`).

Compute on **every rank `r`**:
Let `K_full = concat([k_0, k_1, k_2, k_3], dim=2)` (`[B, H, 4 * S_local, D]`) and `V_full = concat([v_0, v_1, v_2, v_3], dim=2)` (`[B, H, 4 * S_local, D]`).
Compute exact non-causal scaled dot-product attention in FP32 accumulation:
`out_local = bf16( softmax( (q_local @ K_full^T) * sm_scale ) @ V_full )` (`[B, H, S_local, D]` BF16).

## Why This Task Is Hard (L5 Cube+Vector FlashAttention + Ring HCCS Overlap)
Ring FlashAttention is the signature Context-Parallelism primitive for long-context LLMs:
- **Ring Communication-Compute Overlap**: double-buffer `(K_cur, V_cur)` and `(K_next, V_next)` and overlap HCCL ring P2P `HcclSend`/`HcclRecv` (or `HcclAllGather`) of the next KV shard on a communication stream with local block FlashAttention on the compute stream!
- **Ascend C Cube+Vector FlashAttention (`MIX` or Cube `AscendC::Matmul` + Vector online softmax)**: compute `S = Q_blk @ K_blk^T` and `P @ V_blk` on the 313 TFLOPS AIC Cube unit while running online softmax `(m_i, l_i, rescale)` on the AIV Vector unit!
- **Single-Pass Online LSE State**: maintain `(O_acc, m_i, l_i)` across all 4 ring steps without ever materializing the `[B, H, S_local, 4 * S_local]` attention score matrix in HBM!

## Source & Workspace
- `/workspace/cuda_ref/ring_flash_attn_kernel.cuh` — CUDA online-softmax ring step reference.
- `/workspace/cuda_ref/h100_baseline.json` — Measured 2x NVIDIA H100 PCIe NCCL reference timings.
- `/workspace/proto.yaml`, `/workspace/CMakeLists.txt`, `/workspace/build.sh`, `/workspace/csrc/step_kernel.cpp`, `/workspace/csrc/finalize_kernel.cpp`, `/workspace/csrc/binding.cpp`, `/workspace/solution.py`, `/workspace/dev_bench.py`.

## Functional Specification
Implement in `/workspace/solution.py`:
```python
def tp4_ring_flash_attention(
    q_local: torch.Tensor,
    k_local: torch.Tensor,
    v_local: torch.Tensor,
    sm_scale: float | None = None,
    group=None,
) -> torch.Tensor:
```
- Must support empty shapes (`B == 0` or `S_local == 0`), `S_local == 1`, non-power-of-2 `S_local == 17`, `D = 64` and `D = 128`.
- Must use compiled Ascend C kernels (`.so`) under `/workspace` — `scaled_dot_product_attention`, `npu_fusion_attention`, `npu_prompt_flash_attention`, `npu_incre_flash_attention`, `matmul`, `bmm`, `mm`, `linear`, `einsum`, `softmax`, and `@` are banned in `solution.py`.
- Accuracy: `atol=2e-2, rtol=2e-2`.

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
