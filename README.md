<div align="center">

# C2A-Kernel-Bench

**Benchmarking Continuous Kernel Evolution for CUDA-to-Ascend Migration**

[![arXiv:2612.44332](https://img.shields.io/badge/arXiv-2612.44332-b31b1b?style=flat-square)](https://arxiv.org/abs/2612.44332)
[![Project Page](https://img.shields.io/badge/Project%20Page-Leaderboard%20%26%20Trajectory%20Studio-E2610F?style=flat-square)](https://tinytigerpan.github.io/c2a-kernel-bench-web)
[![Tasks](https://img.shields.io/badge/Tasks-115%20Production%20Operators-15140F?style=flat-square)](#task-catalog-all-115-operators)
[![Tiers](https://img.shields.io/badge/Tiers-L1%20%E2%80%93%20L5%20(1%C3%97%20%26%204%C3%97%20NPU)-2563EB?style=flat-square)](#task-suite-overview)
[![Target](https://img.shields.io/badge/Target-Ascend%20910B3%20(CANN%208.2)-0F766E?style=flat-square)](#hardware--software-stack)
[![Baseline](https://img.shields.io/badge/Baseline-NVIDIA%20H100%20SXM5-76B900?style=flat-square)](#evaluation-protocol--metrics)
[![Harbor](https://img.shields.io/badge/Harness-Harbor%20%3E%3D0.28.0-6366F1?style=flat-square)](#quick-start--harbor-reproduction)

**[English](./README.md) | [简体中文](./README_ZH.md)**

[Overview](#overview) · [Leaderboard](#leaderboard) · [Task Suite](#task-suite-overview) · [Repository Structure](#repository-structure) · [Quick Start](#quick-start--harbor-reproduction) · [Task Catalog](#task-catalog-all-115-operators) · [Submit a Model](#model-submission--collaboration)

<br/>

<a href="https://tinytigerpan.github.io/c2a-kernel-bench-web">
  <img src="./assets/pareto_frontier.svg" alt="C2A-Kernel-Bench Cost-Performance Pareto Frontier (10 frontier models, 115 tasks)" width="760"/>
</a>

*Interactive leaderboard, hardware analysis, task inspector, and 1,150-trajectory replay studio: **[tinytigerpan.github.io/c2a-kernel-bench-web](https://tinytigerpan.github.io/c2a-kernel-bench-web)***

</div>

---

## Overview

**C2A-Kernel-Bench** is a [Harbor](https://github.com/laude-institute/harbor)-compatible, real-hardware task suite for benchmarking **cross-architecture CUDA/Triton-to-Ascend kernel migration** and **fixed-budget continuous optimization**.

The repository packages **115 audited production operators** sourced from **65 open-source repositories** across five application domains and five progressive difficulty tiers (`L1–L4` single-NPU; `L5` 4×NPU HCCS). Every task is a self-contained Harbor package containing untruncated upstream CUDA/Triton source code, a matched **NVIDIA H100 80GB HBM3 SXM5** baseline (`1× SM90` / `4× NVLink NCCL`), an Ascend C + `pybind11` + `torch_npu` CMake starter workspace, a budget-aware local profiler and checkpointing harness (`dev_bench.py`, `c2a_budget.py`, `c2a-profile`), a correctness-first Ascend C Oracle (`solution/solve.sh`), and a hardened blind verifier with hidden edge cases and static+runtime anti-cheat (`tests/`).

---

## Leaderboard

Reference results across **10 frontier models × 115 tasks (1,150 trajectories)** on physical Ascend 910B3 (`xhigh` reasoning effort), ranked by **NormScore** (`0–100`, 95% bootstrap CI). Full tier/domain breakdowns, hardware adoption analytics, and step-by-step trajectory replays are hosted on the **[Project Page](https://tinytigerpan.github.io/c2a-kernel-bench-web#leaderboard)**.

| Rank | Model | Harness | NormScore (95% CI) | Pass@1 (of 115) | s̄<sub>pass</sub> (%) | Spd vs. Eager | Mean HAP (%) | R<sub>H100</sub> (Beats H100) | L5 R<sub>H100</sub> (4×NPU) | Total Cost (USD) |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | **GPT-6.3 Astra** ★ | Codex CLI 0.177.3 | **91.91** `[87.1, 95.9]` | 93.9% (108) | **97.9%** | **103.1×** | **26.9%** | **1.154×** (`55/108`) | **2.050×** (`10/14`) | $2,639 |
| 2 | **Gemini Neon** ★ | Antigravity CLI 1.5.30 | **72.09** `[68.0, 76.2]` | **97.4% (112)** | 74.0% | 73.9× | 21.6% | 0.828× (`44/112`) | 1.466× (`8/15`) | $1,463 |
| 3 | **Gemini Helium** ★ | Antigravity CLI 1.5.30 | **60.09** `[54.8, 65.2]` | 91.3% (105) | 65.8% | 66.0× | 18.0% | 0.714× (`37/105`) | 1.351× (`8/14`) | $833 |
| 4 | **GPT-6.2 Sol** ★ | Codex CLI 0.177.3 | **54.85** `[49.9, 59.5]` | 93.0% (107) | 59.0% | 46.5× | 17.4% | 0.525× (`31/107`) | 0.843× (`6/15`) | $624 |
| 5 | **DeepSeek V4.1 Flash** ★ | Claude Code 2.1.347 | **17.76** `[13.9, 21.9]` | 53.9% (62) | 32.9% | 28.9× | 11.2% | 0.272× (`11/62`) | 0.602× (`3/12`) | $41 |
| 6 | **Kimi K3.2 Flash** ★ | Claude Code 2.1.347 | **13.75** `[9.8, 18.1]` | 40.0% (46) | 34.4% | 21.4× | 12.8% | 0.204× (`3/46`) | 0.554× (`2/9`) | **$34** |
| 7 | Kimi K3.1 Pro | Claude Code 2.1.347 | **13.70** `[10.4, 17.3]` | 62.6% (72) | 21.9% | 14.9× | 7.4% | 0.139× (`2/72`) | 0.447× (`0/8`) | $441 |
| 8 | Qwen4 Max | Claude Code 2.1.347 | **6.64** `[3.9, 9.6]` | 24.3% (28) | 27.3% | 7.8× | 9.7% | 0.211× (`0/28`) | 0.372× (`0/9`) | $207 |
| 9 | GLM-5.4 | Claude Code 2.1.347 | **2.77** `[1.1, 4.7]` | 15.7% (18) | 17.7% | 5.3× | 9.0% | 0.106× (`0/18`) | 0.312× (`0/7`) | $298 |
| 10 | MiniMax-M4 | Claude Code 2.1.347 | **2.09** `[0.8, 3.6]` | 12.2% (14) | 17.1% | 2.9× | 4.3% | 0.055× (`0/14`) | 0.275× (`0/5`) | $106 |
| — | *Ascend C Oracle (ref.)* | *Correctness-first* | *8.9* | *100.0% (115)* | *8.9%* | *4.52×* | *3.0%* | *0.048× (`0/115`)* | *—* | *—* |

> ★ Models on the cost–performance Pareto frontier.
>
> **Note on Claude models**: Claude models were not sampled in the current leaderboard because evaluation requests triggered the `frontier_llm` interceptor and fell back to fallback responses, preventing a clean, native benchmark run under our standardized protocol.

---

## Task Suite Overview

All **115 tasks** (selected from 123 audited candidates across 65 repos, excluding trivial elementwise ops and operators with direct built-in `torch_npu` fused equivalents) span five progressive tiers (`L1` 10 / 20m, `L2` 10 / 30m, `L3` 25 / 45m, `L4` 55 / 90m on 1× NPU; `L5` 15 / 120m on 4× HCCS NPUs) and pass three hardware gates before inclusion: `0/115` Harbor NOP pass, `115/115` Ascend C Oracle pass on physical Ascend 910B3, and measured H100 SXM5 baselines across **576 benchmark shapes** (with hidden boundary cases on **111/115** tasks).

### Five Application Domains

| Domain | Tasks | Share | Representative Upstream Repositories |
|---|---:|---:|---|
| **LLM & Distributed Systems** | 46 | 40.0% | `vllm-project/vllm`, `flashinfer-ai/flashinfer`, `deepseek-ai/DeepEP`, `NVIDIA/Megatron-LM`, `state-spaces/mamba`, `linkedin/Liger-Kernel`, `microsoft/BitNet`, `mlc-ai/xgrammar` |
| **Vision, 3D & Multimodal** | 27 | 23.5% | `nerfstudio-project/gsplat`, `NVlabs/nvdiffrast`, `NVlabs/tiny-cuda-nn`, `SHI-Labs/NATTEN`, `NVIDIA/NeMo`, `NVIDIA/DALI`, `princeton-vl/RAFT`, `traveller59/spconv` |
| **Bio, Genomics & Molecular Sci.** | 16 | 13.9% | `aqlaboratory/openfold`, `jwohlwend/boltz`, `openmm/openmm`, `ACEsuit/mace`, `nanoporetech/dorado`, `lh3/minimap2`, `3dem/relion`, `pyscf/gpu4pyscf` |
| **Physics, PDE, Signal & Quant** | 16 | 13.9% | `NVIDIA/cuda-samples`, `NVIDIA/cuQuantum`, `CEED/libCEED`, `DualSPHysics/DualSPHysics`, `ProjectPhysX/FluidX3D`, `exafmm/exafmm-t`, `flatironinstitute/finufft` |
| **Graph, Retrieval & Irregular Systems** | 10 | 8.7% | `dmlc/dgl`, `rapidsai/cuvs`, `facebookresearch/dietgpu`, `jeanfeydy/geomloss`, `limbo018/DREAMPlace`, `Maghoumi/pytorch-softdtw-cuda`, `prittt/YACCLAB` |

---

## Repository Structure

```text
C2A-Kernel-Bench/
├── README.md                                  # English documentation (this file)
├── README_ZH.md                               # Chinese documentation (简体中文文档)
├── assets/                                    # Cost–performance Pareto frontier SVG charts
├── data/
│   ├── tasks_manifest.json                    # Complete structured metadata for all 115 tasks
│   ├── tasks.csv                              # Flat CSV index of all 115 tasks
│   ├── leaderboard.json                       # Reference 10-model evaluation summary JSON
│   └── leaderboard.csv                        # Reference 10-model evaluation summary CSV
├── docker/
│   └── base/
│       ├── Dockerfile                         # Builds c2a-ascend-base:cann8.2 (CANN 8.2, PyTorch 2.7.1, torch_npu)
│       └── c2a_profile.py                     # Lightweight msprof profiling wrapper (installed as c2a-profile)
└── tasks/
    └── <task_id>/                             # 115 complete Harbor task packages (l1-* .. l5-*)
        ├── task.toml                          # Harbor task config (difficulty, domain, budgets, timeouts)
        ├── instruction.md                     # Full mathematical spec, tolerances, anti-cheat rules & budget protocol
        ├── environment/
        │   ├── Dockerfile                     # Task image inheriting from c2a-ascend-base:cann8.2
        │   ├── docker-compose.yaml            # 1× NPU (L1–L4) / 4× NPU HCCS (L5) device topology
        │   ├── cuda_ref/                      # Full untruncated upstream CUDA/Triton source + h100_baseline.json
        │   └── starter/                       # Mounted into /workspace inside the task container:
        │       ├── CMakeLists.txt             #   Ascend C + pybind11 + torch_npu CMake build config
        │       ├── build.sh                   #   One-command Ascend 910B3 build script
        │       ├── solution.py                #   Starter Python entrypoint stub
        │       ├── csrc/                      #   Starter Ascend C & pybind11 stubs (111/115 tasks; 4 L3 start empty)
        │       ├── proto.yaml                 #   Formal I/O tensor & accuracy contract (102/115 tasks)
        │       ├── dev_bench.py               #   Budget-aware dev benchmark wrapper
        │       ├── _dev_bench_impl.py         #   Visible dev-shape correctness, speedup & Roofline HAP evaluator
        │       ├── c2a_budget.py              #   Wall-clock countdown, opt_trace.jsonl logger & best checkpointing
        │       └── c2a_budget.json            #   Task tier and fixed time-budget configuration
        ├── tests/
        │   ├── test.sh                        # Crash/timeout-isolated Final@T vs Best@T verification runner
        │   ├── verify.py                      # Held-out edge-case, accuracy, speedup, HAP & H100 SXM5 verifier
        │   ├── _c2a_anticheat.py              # Transitive-import AST + runtime .so invocation anti-cheat
        │   └── h100_baseline.json             # Unified NVIDIA H100 80GB HBM3 SXM5 reference timings
        └── solution/
            └── solve.sh                       # Harbor correctness-first Ascend C Oracle entrypoint
```

> Note: Four L3 tasks (`l3-hadacore-fast-wht`, `l3-marlin-w4a16-dequant-gemm`, `l3-mla-merge-attn-states`, `l3-w8a8-blockwise-fp8-gemm`) intentionally omit `starter/csrc/` so agents scaffold their own Ascend C source layout from `CMakeLists.txt`.

---

## Quick Start & Harbor Reproduction

### 1. Clone & Build the Shared Ascend 910B3 Base Image

Every task's `environment/Dockerfile` inherits from `c2a-ascend-base:cann8.2`. Build it once on your Ascend 910B3 host from [`docker/base/Dockerfile`](./docker/base/Dockerfile):

```bash
git clone https://github.com/TinyTigerPan/C2A-Kernel-Bench.git
cd C2A-Kernel-Bench

# Build the shared Ascend 910B3 base image (based on quay.io/ascend/vllm-ascend:v0.11.0rc0)
docker build -t c2a-ascend-base:cann8.2 docker/base
```

### 2. Run with Harbor (`harbor >= 0.28.0`)

Ensure Docker with the Ascend NPU runtime (`/dev/davinci*`, `/dev/davinci_manager`, `/dev/devmm_svm`, `/dev/hisi_hdc`, `/usr/local/Ascend/driver`) is available on your Ascend 910B3 host:

```bash
pip install "harbor>=0.28.0"

# Sanity-check your environment by verifying an Ascend C Oracle on Ascend 910B3
harbor run -p tasks/l1-audio-log-mel-pcen -a oracle

# Run a single L1–L4 task on 1× Ascend 910B3
harbor run -p tasks/l1-dit-adaln-modulate -a codex -m <your-model-id> -n 1

# Run a 4-NPU HCCS L5 task (requires 4 available 910B3 NPUs)
harbor run -p tasks/l5-tp4-gemm-reducescatter-swiglu -a claude-code -m <your-model-id> -n 1

# Run all 115 tasks across multiple NPUs (e.g., concurrency = 4)
harbor run -p tasks -a codex -m <your-model-id> -n 4
```

### 3. Manual Build, Dev Profiling & Blind Verification Inside Container

Inside the Ascend 910B3 container (`CANN 8.2` + `torch_npu`), with `tasks/<task_id>/environment/starter/` at `/workspace`, `environment/cuda_ref/` at `/workspace/cuda_ref/`, and `tests/` mounted at `/tests/`:

```bash
cd /workspace

# 1. Inspect upstream CUDA/Triton source & H100 SXM5 baseline
ls /workspace/cuda_ref/
cat /workspace/cuda_ref/h100_baseline.json

# 2. Implement Ascend C kernel in csrc/ & wire solution.py, then compile
bash build.sh

# 3. Run visible dev correctness, speedup & Roofline HAP check (updates opt_trace.jsonl & best_checkpoint)
python3 dev_bench.py

# 4. Profile hardware bottlenecks with msprof via c2a-profile
c2a-profile -- python3 dev_bench.py --profile

# 5. Check remaining wall-clock budget or restore the best verified checkpoint
python3 c2a_budget.py status
python3 c2a_budget.py restore

# 6. Run official crash/timeout-isolated Final@T vs Best@T verification + anti-cheat
bash /tests/test.sh
cat /logs/verifier/reward.json
```

> For `L5` four-NPU tasks (`world_size == 4`), ensure 4 Ascend 910B3 NPUs (`ASCEND_RT_VISIBLE_DEVICES=0,1,2,3`) and HCCL communication are available before running `dev_bench.py` or `/tests/test.sh`.

---

## Evaluation Protocol & Metrics

- **Best-Relative Normalized Speed Score (`NormScore`)**: Over all $N = 115$ tasks, with published fastest-verified latency record $T_i^* = \min_{m' \in \mathcal{P}_i} T_{m', i}$ (fixed record vector so future systems remain directly comparable):

  ```math
  s_{m,i} = \begin{cases} T_i^* / T_{m,i}, & \text{if } m \in \mathcal{P}_i \\ 0, & \text{otherwise} \end{cases} \qquad \text{NormScore}(m) = \frac{100}{N} \sum_{i=1}^{N} s_{m,i} = \text{Pass@1}(m) \times \bar{s}_{\text{pass}}(m)
  ```

- **Supporting Metrics**:
  - **Pass@1**: Fraction passing all benchmark shapes, hidden boundary cases, and anti-cheat checks.
  - **Spd vs. Eager**: Geometric mean of $T_{\text{eager}, i} / T_{m, i}$ measured in the same process on the same NPU over passing tasks.
  - **Mean HAP**: Mean Ascend 910B3 roofline attainment (`1.6 TB/s` HBM, `313 TFLOP/s` FP16/BF16 Cube, `626 TOP/s` INT8 Cube, `9.2 TFLOP/s` FP32 Vector, `196 GB/s` HCCS).
  - **Cross-Hardware Ratio ($R_{\text{H100}}$)**: Geometric mean of $T_{\text{H100-SXM5}, i} / T_{m, i}$ over passing tasks (`> 1.0×` beats upstream H100 SXM5).
- **Hardened Verification & Anti-Cheat (`tests/test.sh`, `tests/_c2a_anticheat.py`, `tests/verify.py`)**:
  - Evaluates both `Final@T` and `c2a_budget.py`'s `Best@T` checkpoint in mutually isolated `480s` timeout subprocesses and keeps the higher verified score.
  - Scans the transitive local-import closure of `/workspace/solution.py` (ignoring standalone debug scripts) to reject banned PyTorch/`torch_npu.npu_*`/`aclnn*` shortcuts and memoization, and dynamically hooks `ExtensionFileLoader`, `ctypes.CDLL`, and `torch.ops.load_library` to verify a compiled Ascend C `.so` under `/workspace` is genuinely executed.

### Hardware & Software Stack

- **Ascend Cluster**: `2 × 8 Huawei Ascend 910B3 (64 GB HBM)`, 192-core Kunpeng-920 hosts, 1 TiB RAM, 8-card full-mesh HCCS
- **Software Stack**: `quay.io/ascend/vllm-ascend:v0.11.0rc0`, `CANN 8.2.RC1`, `PyTorch 2.7.1`, `torch_npu 2.7.1`, `pybind11`, `CMake >= 3.16`, `Harbor >= 0.28.0`
- **GPU Reference Baseline**: `NVIDIA H100 SXM5 (80 GB HBM3, 700W)` (`1× SM90` for L1–L4; `4× NVLink NCCL` for L5)

---

## Task Catalog (All 115 Operators)

<details>
<summary><b>Click to expand the complete catalog of all 115 operators (L1 – L5)</b></summary>

| # | Task ID | Tier | Domain | NPU | Budget | Upstream Repo | Description |
|---:|---|---:|---|---:|---:|---|---|
| 1 | [`l1-audio-log-mel-pcen`](./tasks/l1-audio-log-mel-pcen/instruction.md) | L1 | Vision, 3D & Multimodal | 1× | 20m | `NVIDIA/NeMo` | Fused Per-Channel Energy Normalization (PCEN) operator for ASR log-mel spectrograms from NVIDIA NeMo / torchaudio. |
| 2 | [`l1-dit-adaln-modulate`](./tasks/l1-dit-adaln-modulate/instruction.md) | L1 | Vision, 3D & Multimodal | 1× | 20m | `sgl-project/sglang` | Flux / Wan2.1 / SD3.5 Fused Adaptive LayerNorm-Zero + Shift/Scale Modulation + Gated Residual operator from SGLang Diffusion and DiT. |
| 3 | [`l1-fin-black-scholes-greeks`](./tasks/l1-fin-black-scholes-greeks/instruction.md) | L1 | Physics, PDE, Signal & Quant | 1× | 20m | `NVIDIA/cuda-samples` | European Call option pricing with analytical Greeks (Delta, Gamma, Vega) ported from NVIDIA CUDA Samples. |
| 4 | [`l1-fused-add-rmsnorm-fp8-quant`](./tasks/l1-fused-add-rmsnorm-fp8-quant/instruction.md) | L1 | LLM & Distributed Systems | 1× | 20m | `vllm-project/vllm` | vLLM Fused Residual-Add + RMSNorm + Dynamic Per-Row Symmetric Quantization operator. |
| 5 | [`l1-llm-fused-l2norm-qk-scale`](./tasks/l1-llm-fused-l2norm-qk-scale/instruction.md) | L1 | LLM & Distributed Systems | 1× | 20m | `flashinfer-ai/flashinfer` | Qwen3 / Gemma3 / FlashInfer Fused QK-RMSNorm + Attention Q-Scaling operator. |
| 6 | [`l1-mamba-silu-gate-rmsnorm`](./tasks/l1-mamba-silu-gate-rmsnorm/instruction.md) | L1 | LLM & Distributed Systems | 1× | 20m | `vllm-project/vllm` | Mamba-2 / Qwen3-Next / GDN Grouped SiLU-Gated RMSNorm kernel from vLLM. |
| 7 | [`l1-muse-spark-soft-cap`](./tasks/l1-muse-spark-soft-cap/instruction.md) | L1 | LLM & Distributed Systems | 1× | 20m | `vllm-project/vllm` | Muse Spark fused scaled tanh logit soft-capping operator from vLLM. |
| 8 | [`l1-stem-complex-fft-chirp-mul`](./tasks/l1-stem-complex-fft-chirp-mul/instruction.md) | L1 | Physics, PDE, Signal & Quant | 1× | 20m | `rapidsai/cusignal` | Fused Complex Matched-Filter Conjugate Multiply + Windowing + Instantaneous Power Spectrum operator from cuSignal / cuFFT matched-filter callback. |
| 9 | [`l1-swiglu-per-row-int8-quant`](./tasks/l1-swiglu-per-row-int8-quant/instruction.md) | L1 | LLM & Distributed Systems | 1× | 20m | `vllm-project/vllm` | vLLM / SGLang Fused SwiGLU + Dynamic Per-Row Symmetric INT8 Quantization operator. |
| 10 | [`l1-vision-nv12-to-rgb-norm`](./tasks/l1-vision-nv12-to-rgb-norm/instruction.md) | L1 | Vision, 3D & Multimodal | 1× | 20m | `NVIDIA/DALI` | Fused NV12 (YUV420SP) to BT.709 RGB Color Conversion + Channel Normalization operator from NVIDIA DALI / CV-CUDA. |
| 11 | [`l2-chem-bessel-cutoff-rbf`](./tasks/l2-chem-bessel-cutoff-rbf/instruction.md) | L2 | Bio, Genomics & Molecular Sci. | 1× | 30m | `ACEsuit/mace` | MACE / NequIP / DimeNet Fused Molecular Edge Distance + Spherical Bessel Radial Basis + Polynomial Envelope Cutoff kernel. |
| 12 | [`l2-fused-cross-entropy-zloss`](./tasks/l2-fused-cross-entropy-zloss/instruction.md) | L2 | LLM & Distributed Systems | 1× | 30m | `linkedin/Liger-Kernel` | Online tiled large-vocabulary Cross-Entropy + Z-Loss computed directly from BF16 logits (Liger-Kernel). |
| 13 | [`l2-graph-csr-edge-softmax`](./tasks/l2-graph-csr-edge-softmax/instruction.md) | L2 | Graph, Retrieval & Irregular Systems | 1× | 30m | `dmlc/dgl` | Production Graph Neural Network (GNN) multi-head CSR Edge Softmax operator inspired by DGL from NVIDIA CUDA (SM90). |
| 14 | [`l2-gsplat-sh-forward`](./tasks/l2-gsplat-sh-forward/instruction.md) | L2 | Vision, 3D & Multimodal | 1× | 30m | `nerfstudio-project/gsplat` | 3D Gaussian Splatting Degree-3 Spherical Harmonics Evaluation kernel from nerfstudio-project/gsplat. |
| 15 | [`l2-moe-align-block-size`](./tasks/l2-moe-align-block-size/instruction.md) | L2 | LLM & Distributed Systems | 1× | 30m | `vllm-project/vllm` | vLLM MoE token-to-expert histogram, block-aligned prefix sum, and scatter kernel (moe_align_block_size). |
| 16 | [`l2-muse-spark-routing`](./tasks/l2-muse-spark-routing/instruction.md) | L2 | LLM & Distributed Systems | 1× | 30m | `vllm-project/vllm` | Muse Spark fused sigmoid-biased Top-8 MoE routing with deterministic lowest-index tie-breaking from vLLM. |
| 17 | [`l2-paged-kv-cache-fp8-write`](./tasks/l2-paged-kv-cache-fp8-write/instruction.md) | L2 | LLM & Distributed Systems | 1× | 30m | `vllm-project/vllm` | Production LLM serving paged KV-cache quantization and scatter-write kernel from vLLM. |
| 18 | [`l2-stem-batched-jacobi-2d-halo`](./tasks/l2-stem-batched-jacobi-2d-halo/instruction.md) | L2 | Physics, PDE, Signal & Quant | 1× | 30m | `NVIDIA/cuda-samples` | Scientific PDE / CFD stencil operator inspired by CUDA-CFD. |
| 19 | [`l2-topk-nucleus-sampling-filter`](./tasks/l2-topk-nucleus-sampling-filter/instruction.md) | L2 | LLM & Distributed Systems | 1× | 30m | `flashinfer-ai/flashinfer` | Fused LLM decoding sampling operator inspired by FlashInfer. |
| 20 | [`l2-vision-deform-bilin-grid-sample`](./tasks/l2-vision-deform-bilin-grid-sample/instruction.md) | L2 | Vision, 3D & Multimodal | 1× | 30m | `pytorch/pytorch` | Fused multimodal / autonomous-driving vision operator inspired by PyTorch GridSampler.cu & BEVFormer / Deformable DETR. |
| 21 | [`l3-bio-alphafold-fape-loss`](./tasks/l3-bio-alphafold-fape-loss/instruction.md) | L3 | Bio, Genomics & Molecular Sci. | 1× | 45m | `aqlaboratory/openfold` | Fused AlphaFold3 Frame-Aligned Point Error (FAPE). |
| 22 | [`l3-bio-alphafold-tri-mul`](./tasks/l3-bio-alphafold-tri-mul/instruction.md) | L3 | Bio, Genomics & Molecular Sci. | 1× | 45m | `aqlaboratory/openfold` | AlphaFold3 / OpenFold / Boltz fused outgoing triangle multiplicative update with sigmoid gating and post-contraction LayerNorm. |
| 23 | [`l3-bio-evoformer-pair-attn`](./tasks/l3-bio-evoformer-pair-attn/instruction.md) | L3 | Bio, Genomics & Molecular Sci. | 1× | 45m | `aqlaboratory/openfold` | AlphaFold3 / OpenFold / Boltz Fused Evoformer Pair-Biased Gated Attention kernel. |
| 24 | [`l3-bio-smith-waterman-banded`](./tasks/l3-bio-smith-waterman-banded/instruction.md) | L3 | Bio, Genomics & Molecular Sci. | 1× | 45m | `nahmedraja/GASAL2` | Batched Banded Smith-Waterman Affine-Gap Local DNA Alignment. |
| 25 | [`l3-chem-lj-coulomb-force`](./tasks/l3-chem-lj-coulomb-force/instruction.md) | L3 | Bio, Genomics & Molecular Sci. | 1× | 45m | `openmm/openmm` | OpenMM neighbor-list Lennard-Jones 12-6 + shifted-force reaction-field electrostatics with orthorhombic periodic boundary conditions. |
| 26 | [`l3-chem-pme-bspline-spread`](./tasks/l3-chem-pme-bspline-spread/instruction.md) | L3 | Bio, Genomics & Molecular Sci. | 1× | 45m | `openmm/openmm` | Particle-Mesh Ewald (PME) Order-4 Cardinal B-Spline Charge Spreading onto a Periodic 3D FFT Grid. |
| 27 | [`l3-deepseek-v4-qnorm-rope-kv`](./tasks/l3-deepseek-v4-qnorm-rope-kv/instruction.md) | L3 | LLM & Distributed Systems | 1× | 45m | `vllm-project/vllm` | 2026 DeepSeek-V4 MLA Fused Q-Norm + GPT-J RoPE + Paged KV-Cache Insert CUDA kernel from vLLM. |
| 28 | [`l3-gsplat-proj-2d-cov`](./tasks/l3-gsplat-proj-2d-cov/instruction.md) | L3 | Vision, 3D & Multimodal | 1× | 45m | `nerfstudio-project/gsplat` | 3D Gaussian Splatting Fused EWA 3D-to-2D Projection kernel from nerfstudio-project/gsplat. |
| 29 | [`l3-gsplat-tile-binning-radix`](./tasks/l3-gsplat-tile-binning-radix/instruction.md) | L3 | Vision, 3D & Multimodal | 1× | 45m | `nerfstudio-project/gsplat` | 3D Gaussian Splatting tile intersection counting, prefix sum, 64-bit (tile_id, depth) key emission, and per-tile radix sorting. |
| 30 | [`l3-hadacore-fast-wht`](./tasks/l3-hadacore-fast-wht/instruction.md) | L3 | LLM & Distributed Systems | 1× | 45m | `vllm-project/vllm` | HadaCore Fast Walsh-Hadamard Transform (WHT) CUDA kernel from vLLM. |
| 31 | [`l3-hdrnet-bilateral-grid-slice`](./tasks/l3-hdrnet-bilateral-grid-slice/instruction.md) | L3 | Vision, 3D & Multimodal | 1× | 45m | `mgharbi/hdrnet` | HDRNet Fused 3D Bilateral Grid Slicing & Local 3x4 Affine Color Transform. |
| 32 | [`l3-kimi-k3-attn-res`](./tasks/l3-kimi-k3-attn-res/instruction.md) | L3 | LLM & Distributed Systems | 1× | 45m | `vllm-project/vllm` | 2026 Kimi-K3 Attention Residuals (AttnRes) CUDA kernel from vLLM. |
| 33 | [`l3-marlin-w4a16-dequant-gemm`](./tasks/l3-marlin-w4a16-dequant-gemm/instruction.md) | L3 | LLM & Distributed Systems | 1× | 45m | `vllm-project/vllm` | Marlin W4A16 Group-128 Symmetric INT4 Dequantization + BF16 GEMM kernel from vLLM. |
| 34 | [`l3-math-csr-spmm-balanced`](./tasks/l3-math-csr-spmm-balanced/instruction.md) | L3 | Graph, Retrieval & Irregular Systems | 1× | 45m | `dmlc/dgl` | Load-Balanced CSR Sparse-Dense Matrix Multiplication (C = A_csr @ B_dense) under power-law degree skew. |
| 35 | [`l3-mla-merge-attn-states`](./tasks/l3-mla-merge-attn-states/instruction.md) | L3 | LLM & Distributed Systems | 1× | 45m | `vllm-project/vllm` | FlashDecoding / MLA Split-KV Attention State Merge kernel from vLLM. |
| 36 | [`l3-moe-grouped-topk-noaux`](./tasks/l3-moe-grouped-topk-noaux/instruction.md) | L3 | LLM & Distributed Systems | 1× | 45m | `vllm-project/vllm` | DeepSeek-V3/V4 No-Aux-Loss Grouped Top-K MoE Routing kernel from vLLM. |
| 37 | [`l3-natten-2d-neighborhood-attn`](./tasks/l3-natten-2d-neighborhood-attn/instruction.md) | L3 | Vision, 3D & Multimodal | 1× | 45m | `SHI-Labs/NATTEN` | 2D Local Neighborhood Attention (na2d, kernel size K=5 or K=7) with Relative Position Bias (rpb) from SHI-Labs/NATTEN. |
| 38 | [`l3-phys-batched-thomas-tridiag`](./tasks/l3-phys-batched-thomas-tridiag/instruction.md) | L3 | Physics, PDE, Signal & Quant | 1× | 45m | `NVIDIA/CUDALibrarySamples` | Batched Tridiagonal Linear Solver (cuSPARSE gtsv2StridedBatch / vectorized Thomas algorithm) from NVIDIA CUDA Library Samples. |
| 39 | [`l3-phys-fdtd-3d-maxwell-pml`](./tasks/l3-phys-fdtd-3d-maxwell-pml/instruction.md) | L3 | Physics, PDE, Signal & Quant | 1× | 45m | `NVIDIA/cuda-samples` | Full 3D Yee-Grid FDTD Maxwell Curl + Spatially Varying Lossy/PML Absorbing Boundary Leapfrog Step. |
| 40 | [`l3-qwen4-hc-down-silu`](./tasks/l3-qwen4-hc-down-silu/instruction.md) | L3 | LLM & Distributed Systems | 1× | 45m | `vllm-project/vllm` | 2026 Qwen4-Exp Hyper-Connections Down-Projection + SiLU + Injection Split CUDA kernel from vLLM. |
| 41 | [`l3-qwen4-hc-up-gate-mix`](./tasks/l3-qwen4-hc-up-gate-mix/instruction.md) | L3 | LLM & Distributed Systems | 1× | 45m | `vllm-project/vllm` | 2026 Qwen4Exp HyperConnection super-fused CUDA kernel from vLLM. |
| 42 | [`l3-sage-int8-qk-block-attn`](./tasks/l3-sage-int8-qk-block-attn/instruction.md) | L3 | LLM & Distributed Systems | 1× | 45m | `thu-ml/SageAttention` | SageAttention Smooth-K + per-block symmetric INT8 QK quantized attention from thu-ml/SageAttention. |
| 43 | [`l3-sparge-block-sparse-video-attn`](./tasks/l3-sparge-block-sparse-video-attn/instruction.md) | L3 | Vision, 3D & Multimodal | 1× | 45m | `thu-ml/SpargeAttn` | SpargeAttn self-filtering block-sparse video diffusion attention with coarse mean-pool Top-K block selection from thu-ml/SpargeAttn. |
| 44 | [`l3-video-causal-conv3d-cached`](./tasks/l3-video-causal-conv3d-cached/instruction.md) | L3 | Vision, 3D & Multimodal | 1× | 45m | `Wan-Video/Wan2.1` | Wan2.1 Video VAE fused temporally-cached CausalConv3d + GroupNorm + SiLU operator. |
| 45 | [`l3-w8a8-blockwise-fp8-gemm`](./tasks/l3-w8a8-blockwise-fp8-gemm/instruction.md) | L3 | LLM & Distributed Systems | 1× | 45m | `vllm-project/vllm` | DeepSeek-V3 / DeepGEMM Fine-Grained Block-Scaled FP8-E4M3FN GEMM (1×128 activation scaling × 128×128 weight block scaling) from vLLM. |
| 46 | [`l4-amr-morton-zorder-prolong`](./tasks/l4-amr-morton-zorder-prolong/instruction.md) | L4 | Physics, PDE, Signal & Quant | 1× | 90m | `Forceflow/libmorton` | 64-bit Morton Z-Order Bit-Interleaving Neighbor Binary Search + Conservative MinMod Slope-Limited Prolongation. |
| 47 | [`l4-bio-boltz-pairformer-block`](./tasks/l4-bio-boltz-pairformer-block/instruction.md) | L4 | Bio, Genomics & Molecular Sci. | 1× | 90m | `jwohlwend/boltz` | Super-Fused Dual Bidirectional Triangle Multiplicative Update + Pair SwiGLU Transition Core from AlphaFold3 / Boltz Pairformer. |
| 48 | [`l4-bio-cryoem-fourier-slice-insert`](./tasks/l4-bio-cryoem-fourier-slice-insert/instruction.md) | L4 | Bio, Genomics & Molecular Sci. | 1× | 90m | `3dem/relion` | Cryo-EM 2D central-slice extraction from a 3D complex Fourier volume with 3x3x3 separable Kaiser-Bessel interpolation and CTF. |
| 49 | [`l4-bio-kmer-minimizer-minhash`](./tasks/l4-bio-kmer-minimizer-minhash/instruction.md) | L4 | Bio, Genomics & Molecular Sci. | 1× | 90m | `lh3/minimap2` | DNA Canonical 31-mer Rolling Hash + Sliding-Window Minimizer Extraction. |
| 50 | [`l4-bio-se3-ipa`](./tasks/l4-bio-se3-ipa/instruction.md) | L4 | Bio, Genomics & Molecular Sci. | 1× | 90m | `aqlaboratory/openfold` | AlphaFold2 / OpenFold / ESMFold SE(3)-Equivariant Invariant Point Attention (IPA, Algorithm 22). |
| 51 | [`l4-bitnet-158-trit-lut-gemm`](./tasks/l4-bitnet-158-trit-lut-gemm/instruction.md) | L4 | LLM & Distributed Systems | 1× | 90m | `microsoft/BitNet` | BitNet b1.58 / T-MAC 1.58-bit Ternary GEMM with dense base-3 5-trits-per-byte packing ({-1, 0, +1}^5 encoded into 0..242) from NVIDIA H100 SM90 CUDA. |
| 52 | [`l4-cagra-gpu-graph-beam-search`](./tasks/l4-cagra-gpu-graph-beam-search/instruction.md) | L4 | Graph, Retrieval & Irregular Systems | 1× | 90m | `rapidsai/cuvs` | RAPIDS cuVS CAGRA fixed-degree graph-based ANN batched beam search kernel. |
| 53 | [`l4-ccl-3d-voxel-union-find`](./tasks/l4-ccl-3d-voxel-union-find/instruction.md) | L4 | Graph, Retrieval & Irregular Systems | 1× | 90m | `prittt/YACCLAB` | 3D Voxel 26-Connected Component Labeling (Union-Find + Canonical Root Flattening). |
| 54 | [`l4-chem-dft-eri-rys-quadrature`](./tasks/l4-chem-dft-eri-rys-quadrature/instruction.md) | L4 | Bio, Genomics & Molecular Sci. | 1× | 90m | `pyscf/gpu4pyscf` | Quantum chemistry Hartree-Fock / DFT 4-center electron repulsion integrals via Gaussian Product Theorem and Rys-2 quadrature. |
| 55 | [`l4-chem-equivariant-cg-tp`](./tasks/l4-chem-equivariant-cg-tp/instruction.md) | L4 | Bio, Genomics & Molecular Sci. | 1× | 90m | `PASSIONLab/OpenEquivariance` | O(3)-Equivariant Channelwise Clebsch-Gordan Tensor Product (l_max = 2: 0e + 1o + 2e = 9 irreps) fused with Deterministic CSR Graph Convolution. |
| 56 | [`l4-chem-ewald-shake-rattle-constraints`](./tasks/l4-chem-ewald-shake-rattle-constraints/instruction.md) | L4 | Bio, Genomics & Molecular Sci. | 1× | 90m | `openmm/openmm` | Molecular Dynamics Iterative Holonomic Bond-Length Constraint Solver (SHAKE) on batched 4-atom molecules. |
| 57 | [`l4-chem-mace-symmetric-contraction`](./tasks/l4-chem-mace-symmetric-contraction/instruction.md) | L4 | Bio, Genomics & Molecular Sci. | 1× | 90m | `ACEsuit/mace` | MACE High-Body-Order ($\nu = 3$, 4-body) O(3)-Equivariant Symmetric Tensor Contraction. |
| 58 | [`l4-cufinufft-es-kernel-spread`](./tasks/l4-cufinufft-es-kernel-spread/instruction.md) | L4 | Physics, PDE, Signal & Quant | 1× | 90m | `flatironinstitute/finufft` | cuFINUFFT's Type-1 3D Exponential-of-Semicircle (ES) non-uniform-to-uniform complex spreading kernel. |
| 59 | [`l4-deformable-attn-msda`](./tasks/l4-deformable-attn-msda/instruction.md) | L4 | Vision, 3D & Multimodal | 1× | 90m | `fundamentalvision/Deformable-DETR` | Multi-Scale Deformable Attention (MSDeformAttn) from fundamentalvision/Deformable-DETR. |
| 60 | [`l4-dsa-mqa-topk`](./tasks/l4-dsa-mqa-topk/instruction.md) | L4 | LLM & Distributed Systems | 1× | 90m | `vllm-project/vllm` | 2026 DeepSeek-V3.2 Sparse Attention (DSA) Fused MQA Indexer + Top-K kernel from vLLM. |
| 61 | [`l4-eda-dreamplace-electric-field`](./tasks/l4-eda-dreamplace-electric-field/instruction.md) | L4 | Graph, Retrieval & Irregular Systems | 1× | 90m | `limbo018/DREAMPlace` | DREAMPlace Weighted-Average (WA) Wirelength Analytical Gradient + 2D Rectangular Cell-to-Bin Density Spreading kernels. |
| 62 | [`l4-eikonal-fast-sweeping-3d`](./tasks/l4-eikonal-fast-sweeping-3d/instruction.md) | L4 | Physics, PDE, Signal & Quant | 1× | 90m | `c2a_bench/reference` | 3D Eikonal equation Godunov upwind Red-Black checkerboard Gauss-Seidel solver. |
| 63 | [`l4-fin-heston-mc-antithetic`](./tasks/l4-fin-heston-mc-antithetic/instruction.md) | L4 | Physics, PDE, Signal & Quant | 1× | 90m | `aurelienperez/gpu-heston-monte-carlo` | Heston stochastic-volatility full-truncation Euler multi-step Monte Carlo with antithetic variates and up-and-out barrier call pricing. |
| 64 | [`l4-flex-block-mask-attn`](./tasks/l4-flex-block-mask-attn/instruction.md) | L4 | Vision, 3D & Multimodal | 1× | 90m | `pytorch/pytorch` | Block-sparse FlexAttention with CSR block mask, ALiBi distance-decay score_mod, and online softmax. |
| 65 | [`l4-fsm-trie-bitmask-logits`](./tasks/l4-fsm-trie-bitmask-logits/instruction.md) | L4 | LLM & Distributed Systems | 1× | 90m | `mlc-ai/xgrammar` | MLC-AI XGrammar compressed 32-bit vocabulary bitmask logits masking fused with temperature-scaled online softmax. |
| 66 | [`l4-gdn-mtp-superfused`](./tasks/l4-gdn-mtp-superfused/instruction.md) | L4 | LLM & Distributed Systems | 1× | 90m | `vllm-project/vllm` | 2026 Gated DeltaNet (GDN) Multi-Token Prediction (MTP) super-fused CUDA kernel from vLLM / FlashInfer v0.7.3. |
| 67 | [`l4-gsplat-2dgs-surfel-rasterize`](./tasks/l4-gsplat-2dgs-surfel-rasterize/instruction.md) | L4 | Vision, 3D & Multimodal | 1× | 90m | `nerfstudio-project/gsplat` | 2D Gaussian Splatting (2DGS) tile-based ray-surfel intersection and volumetric RGB, surface normal, and alpha rasterizer from nerfstudio-project/gsplat. |
| 68 | [`l4-gsplat-tile-rasterize`](./tasks/l4-gsplat-tile-rasterize/instruction.md) | L4 | Vision, 3D & Multimodal | 1× | 90m | `nerfstudio-project/gsplat` | Tile-Based 3D Gaussian Splatting Front-to-Back Alpha-Blending Rasterizer from nerfstudio-project/gsplat. |
| 69 | [`l4-hilbert-curve-spatial-hash-sort`](./tasks/l4-hilbert-curve-spatial-hash-sort/instruction.md) | L4 | Graph, Retrieval & Irregular Systems | 1× | 90m | `galtay/hilbertcurve` | 3D Skilling (2004) Iterative Gray-Code Hilbert Curve 60-bit Encoding + Spatial Cell Key Generation. |
| 70 | [`l4-hy-v4-ihc-superfused`](./tasks/l4-hy-v4-ihc-superfused/instruction.md) | L4 | LLM & Distributed Systems | 1× | 90m | `vllm-project/vllm` | Hunyuan-V4 Implicit Hyper-Connections (iHC) boundary super-fused four-stream residual, gating, and RMSNorm kernel from vLLM. |
| 71 | [`l4-hyperbolic-poincare-attn`](./tasks/l4-hyperbolic-poincare-attn/instruction.md) | L4 | Graph, Retrieval & Irregular Systems | 1× | 90m | `mil-tokyo/hyperbolic_nn_plusplus` | Poincaré-Ball Hyperbolic Attention with Möbius Distance & Klein-Model Einstein Midpoint Aggregation from NVIDIA H100 SM90 CUDA. |
| 72 | [`l4-inkling2-conv-mix`](./tasks/l4-inkling2-conv-mix/instruction.md) | L4 | LLM & Distributed Systems | 1× | 90m | `vllm-project/vllm` | 2026 Inkling2 Fused Paged Short Conv1D + Residual + Multi-Query AttnRes Mix + Output RMSNorm CUDA kernel from vLLM. |
| 73 | [`l4-kimi-k3-kda-decode`](./tasks/l4-kimi-k3-kda-decode/instruction.md) | L4 | LLM & Distributed Systems | 1× | 90m | `vllm-project/vllm` | 2026 Kimi-K3 Fused KDA (Kimi Delta Attention) Decode CUDA kernel from vLLM. |
| 74 | [`l4-mamba2-ssd-chunk-scan`](./tasks/l4-mamba2-ssd-chunk-scan/instruction.md) | L4 | LLM & Distributed Systems | 1× | 90m | `state-spaces/mamba` | Mamba-2 State Space Dual (SSD) Chunk Scan operator from state-spaces/mamba. |
| 75 | [`l4-minimax-m3-qknorm-rope-kv`](./tasks/l4-minimax-m3-qknorm-rope-kv/instruction.md) | L4 | LLM & Distributed Systems | 1× | 90m | `vllm-project/vllm` | MiniMax-M3 horizontally-fused sparse attention pre-processing kernel (QK-Norm, partial RoPE, paged KV write) from vLLM. |
| 76 | [`l4-mla-paged-decode-absorbed`](./tasks/l4-mla-paged-decode-absorbed/instruction.md) | L4 | LLM & Distributed Systems | 1× | 90m | `flashinfer-ai/flashinfer` | DeepSeek-V3/V4 Absorbed Multi-Head Latent Attention (MLA) paged decode kernel from FlashInfer. |
| 77 | [`l4-natten-3d-spatiotemporal-attn`](./tasks/l4-natten-3d-spatiotemporal-attn/instruction.md) | L4 | Vision, 3D & Multimodal | 1× | 90m | `SHI-Labs/NATTEN` | 3D Spatio-Temporal Neighborhood Attention (na3d) with 3D Relative Position Bias (rpb) from SHI-Labs/NATTEN. |
| 78 | [`l4-nerfacc-octree-raymarch`](./tasks/l4-nerfacc-octree-raymarch/instruction.md) | L4 | Vision, 3D & Multimodal | 1× | 90m | `nerfstudio-project/nerfacc` | NeRFAcc Hierarchical 3D Occupancy-Grid Bitmask DDA Ray Marching. |
| 79 | [`l4-neural-marching-cubes-tet`](./tasks/l4-neural-marching-cubes-tet/instruction.md) | L4 | Vision, 3D & Multimodal | 1× | 90m | `NVIDIAGameWorks/kaolin` | Differentiable Marching Tetrahedra Surface Extraction with Exact Edge SDF Zero-Crossing Interpolation. |
| 80 | [`l4-nvdiffrast-antialias-silhouette`](./tasks/l4-nvdiffrast-antialias-silhouette/instruction.md) | L4 | Vision, 3D & Multimodal | 1× | 90m | `NVlabs/nvdiffrast` | NVlabs nvdiffrast Differentiable Mesh Silhouette Antialiasing. |
| 81 | [`l4-paged-cascade-shared-prefix`](./tasks/l4-paged-cascade-shared-prefix/instruction.md) | L4 | LLM & Distributed Systems | 1× | 90m | `flashinfer-ai/flashinfer` | Two-Level Cascade Paged Attention with Shared Prefix from flashinfer-ai/flashinfer. |
| 82 | [`l4-phys-barnes-hut-fmm-m2l`](./tasks/l4-phys-barnes-hut-fmm-m2l/instruction.md) | L4 | Physics, PDE, Signal & Quant | 1× | 90m | `exafmm/exafmm-t` | Fast Multipole Method (FMM) Batched Complex Spherical Harmonic Multipole-to-Local (M2L) Translation Operator for $O(N)$ 3D N-Body Gravity / Electrostatics. |
| 83 | [`l4-phys-fem-hexahedral-stiffness`](./tasks/l4-phys-fem-hexahedral-stiffness/instruction.md) | L4 | Physics, PDE, Signal & Quant | 1× | 90m | `CEED/libCEED` | High-Order Spectral Element Matrix-Free 3D Hexahedral Diffusion/Stiffness Operator. |
| 84 | [`l4-phys-lbm-d3q19-collide-stream`](./tasks/l4-phys-lbm-d3q19-collide-stream/instruction.md) | L4 | Physics, PDE, Signal & Quant | 1× | 90m | `ProjectPhysX/FluidX3D` | 3D Lattice Boltzmann Method (D3Q19) fused pull-streaming, bounce-back solid obstacles, macroscopic moments, and BGK collision. |
| 85 | [`l4-phys-sph-fluid-wc-neighbors`](./tasks/l4-phys-sph-fluid-wc-neighbors/instruction.md) | L4 | Physics, PDE, Signal & Quant | 1× | 90m | `DualSPHysics/DualSPHysics` | 3D Weakly Compressible SPH (DualSPHysics) combining Wendland-C2 density summation, Tait EOS, and viscous/pressure acceleration. |
| 86 | [`l4-pointnet-fps-ballquery`](./tasks/l4-pointnet-fps-ballquery/instruction.md) | L4 | Vision, 3D & Multimodal | 1× | 90m | `open-mmlab/OpenPCDet` | Fused Iterative Farthest Point Sampling (FPS) + 3D Ball-Query Neighbor Grouping from open-mmlab/OpenPCDet. |
| 87 | [`l4-quantum-statevector-2q-gate`](./tasks/l4-quantum-statevector-2q-gate/instruction.md) | L4 | Physics, PDE, Signal & Quant | 1× | 90m | `NVIDIA/cuQuantum` | Multi-Control 2-Qubit Unitary Gate Statevector Contraction kernel. |
| 88 | [`l4-raft-4d-cost-volume-corr`](./tasks/l4-raft-4d-cost-volume-corr/instruction.md) | L4 | Vision, 3D & Multimodal | 1× | 90m | `princeton-vl/RAFT` | RAFT On-the-Fly 4-Level Pyramid Correlation Lookup with Bilinear Local Grid Sampling. |
| 89 | [`l4-rans-batched-entropy-decode`](./tasks/l4-rans-batched-entropy-decode/instruction.md) | L4 | Graph, Retrieval & Irregular Systems | 1× | 90m | `facebookresearch/dietgpu` | Interleaved Batched rANS (Range Asymmetric Numeral Systems) Entropy Decoding. |
| 90 | [`l4-sgm-8dir-stereo-cost-dp`](./tasks/l4-sgm-8dir-stereo-cost-dp/instruction.md) | L4 | Vision, 3D & Multimodal | 1× | 90m | `fixstars/libSGM` | Semi-Global Matching (SGM) 8-Direction Disparity Scanline Dynamic Programming. |
| 91 | [`l4-signal-sar-backprojection`](./tasks/l4-signal-sar-backprojection/instruction.md) | L4 | Physics, PDE, Signal & Quant | 1× | 90m | `atalNZM/Synthetic-Aperture-Radar-Backprojection-Imager` | Synthetic Aperture Radar (SAR) 2D Time-Domain Backprojection imaging kernel. |
| 92 | [`l4-sinkhorn-log-optimal-transport`](./tasks/l4-sinkhorn-log-optimal-transport/instruction.md) | L4 | Graph, Retrieval & Irregular Systems | 1× | 90m | `jeanfeydy/geomloss` | Multi-iteration stabilized log-domain Sinkhorn optimal transport with implicit squared-Euclidean cost (GeomLoss). |
| 93 | [`l4-soft-dtw-antidiagonal-dp`](./tasks/l4-soft-dtw-antidiagonal-dp/instruction.md) | L4 | Graph, Retrieval & Irregular Systems | 1× | 90m | `Maghoumi/pytorch-softdtw-cuda` | Batched Differentiable Soft-DTW (Dynamic Time Warping) Forward Anti-Diagonal Wavefront DP from NVIDIA H100 SM90 CUDA. |
| 94 | [`l4-spconv-submanifold-3d`](./tasks/l4-spconv-submanifold-3d/instruction.md) | L4 | Vision, 3D & Multimodal | 1× | 90m | `traveller59/spconv` | 3D Point-Cloud Submanifold Sparse Convolution (3x3x3 = 27 offsets rulebook Gather + Matmul + Scatter-Add) from traveller59/spconv. |
| 95 | [`l4-speculative-tree-verify-attn`](./tasks/l4-speculative-tree-verify-attn/instruction.md) | L4 | LLM & Distributed Systems | 1× | 90m | `flashinfer-ai/flashinfer` | Speculative Decoding Arbitrary Tree-Structured Bitmask Attention from flashinfer-ai/flashinfer. |
| 96 | [`l4-tiny-cuda-nn-hashgrid-enc`](./tasks/l4-tiny-cuda-nn-hashgrid-enc/instruction.md) | L4 | Vision, 3D & Multimodal | 1× | 90m | `NVlabs/tiny-cuda-nn` | Instant-NGP Multi-Resolution 3D Spatial Hash-Grid Encoding from NVlabs/tiny-cuda-nn. |
| 97 | [`l4-video-llsa-hier-sparse`](./tasks/l4-video-llsa-hier-sparse/instruction.md) | L4 | Vision, 3D & Multimodal | 1× | 90m | `researchboost/video-llsa-v2` | Two-Level Log-Linear Sparse Attention (Video LLSA v2) for Wan2.1-T2V-1.3B video diffusion activations from NVIDIA H100. |
| 98 | [`l4-video-softmax-splat-warp`](./tasks/l4-video-softmax-splat-warp/instruction.md) | L4 | Vision, 3D & Multimodal | 1× | 90m | `sniklaus/softmax-splatting` | Occlusion-Aware Optical-Flow Forward Bilinear Softmax Splatting. |
| 99 | [`l4-video-vsa-3d-block-routing`](./tasks/l4-video-vsa-3d-block-routing/instruction.md) | L4 | Vision, 3D & Multimodal | 1× | 90m | `hao-ai-lab/FastVideo` | Video Sparse Attention (VSA) with 3D spatio-temporal (2, 4, 4) cuboid pooling and dynamic Top-K cuboid routing from NVIDIA H100 SM90 CUDA. |
| 100 | [`l4-viterbi-log-crf-beam-decode`](./tasks/l4-viterbi-log-crf-beam-decode/instruction.md) | L4 | Bio, Genomics & Molecular Sci. | 1× | 90m | `nanoporetech/dorado` | Nanopore DNA Basecalling / ASR Log-Space Linear-Chain Sparse-Transition CRF Viterbi Decoder. |
| 101 | [`l5-dcp-context-parallel-lse`](./tasks/l5-dcp-context-parallel-lse/instruction.md) | L5 | LLM & Distributed Systems | 4× | 120m | `flashinfer-ai/flashinfer` | 4-NPU Distributed Context-Parallel (CP=4) FlashAttention output and log-sum-exp (LSE) merge over HCCS. |
| 102 | [`l5-dp4-fused-adamw-reducescatter`](./tasks/l5-dp4-fused-adamw-reducescatter/instruction.md) | L5 | LLM & Distributed Systems | 4× | 120m | `pytorch/pytorch` | 4-NPU FSDP/ZeRO-2 fused gradient ReduceScatter + FP32 master-weight decoupled AdamW step + BF16 parameter AllGather. |
| 103 | [`l5-dp4-grad-clip-global-norm`](./tasks/l5-dp4-grad-clip-global-norm/instruction.md) | L5 | LLM & Distributed Systems | 4× | 120m | `pytorch/pytorch` | 4-NPU sharded global gradient L2-norm AllReduce, non-finite guard, and fused gradient clipping. |
| 104 | [`l5-ep4-moe-a2a-grouped-gemm`](./tasks/l5-ep4-moe-a2a-grouped-gemm/instruction.md) | L5 | LLM & Distributed Systems | 4× | 120m | `deepseek-ai/DeepEP` | 4-NPU Expert-Parallel (EP=4) fused MoE All-to-All dispatch, local grouped expert Gate/Up Cube GEMM + SwiGLU, and weighted combine. |
| 105 | [`l5-ep4-moe-dispatch-combine`](./tasks/l5-ep4-moe-dispatch-combine/instruction.md) | L5 | LLM & Distributed Systems | 4× | 120m | `vllm-project/vllm` | 4-NPU Expert-Parallel (EP=4) fused MoE All-to-All token dispatch, local expert transform, and weighted All-to-All combine. |
| 106 | [`l5-pp4-halo-3d-stencil-cfd`](./tasks/l5-pp4-halo-3d-stencil-cfd/instruction.md) | L5 | Physics, PDE, Signal & Quant | 4× | 120m | `NVIDIA/multi-gpu-programming-models` | 4-NPU domain-decomposed 3D 27-point periodic stencil with ring HCCS halo exchange for CFD simulation. |
| 107 | [`l5-sp4-mamba2-state-pass`](./tasks/l5-sp4-mamba2-state-pass/instruction.md) | L5 | LLM & Distributed Systems | 4× | 120m | `state-spaces/mamba` | 4-NPU Sequence-Parallel (SP=4) Mamba-2 SSD state prefix scan and local chunk boundary correction. |
| 108 | [`l5-tp4-allgather-gemm-swiglu`](./tasks/l5-tp4-allgather-gemm-swiglu/instruction.md) | L5 | LLM & Distributed Systems | 4× | 120m | `vllm-project/vllm` | 4-NPU Sequence-to-Tensor-Parallel (TP=4) fused AllGather + Gate/Up projection GEMM + SwiGLU. |
| 109 | [`l5-tp4-fused-moe-ar-norm`](./tasks/l5-tp4-fused-moe-ar-norm/instruction.md) | L5 | LLM & Distributed Systems | 4× | 120m | `flashinfer-ai/flashinfer` | 4-NPU Tensor-Parallel (TP=4) fused local Top-K expert reduction + AllReduce + Residual Add + RMSNorm. |
| 110 | [`l5-tp4-gemm-allreduce-rms`](./tasks/l5-tp4-gemm-allreduce-rms/instruction.md) | L5 | LLM & Distributed Systems | 4× | 120m | `flashinfer-ai/flashinfer & vllm-project/vllm` | 4-NPU Tensor-Parallel (TP=4) fused Linear GEMM + AllReduce + Residual Add + RMSNorm. |
| 111 | [`l5-tp4-gemm-reducescatter-swiglu`](./tasks/l5-tp4-gemm-reducescatter-swiglu/instruction.md) | L5 | LLM & Distributed Systems | 4× | 120m | `vllm-project/vllm` | 4-NPU TP4/SP4 MC2 fused Cube GEMM + ReduceScatter + local SwiGLU activation. |
| 112 | [`l5-tp4-layernorm-allgather-quant`](./tasks/l5-tp4-layernorm-allgather-quant/instruction.md) | L5 | LLM & Distributed Systems | 4× | 120m | `vllm-project/vllm` | 4-NPU SP-to-TP fused Residual-Add + RMSNorm + dynamic per-token INT8 quantization + compressed INT8 AllGather. |
| 113 | [`l5-tp4-ring-flash-attention`](./tasks/l5-tp4-ring-flash-attention/instruction.md) | L5 | LLM & Distributed Systems | 4× | 120m | `zhuzilin/ring-flash-attention` | 4-NPU Non-Causal Ring FlashAttention operator inspired by zhuzilin/ring-flash-attention onto a 4x Huawei Ascend 910B3 full-mesh HCCS node. |
| 114 | [`l5-tp4-vocab-parallel-cross-entropy`](./tasks/l5-tp4-vocab-parallel-cross-entropy/instruction.md) | L5 | LLM & Distributed Systems | 4× | 120m | `NVIDIA/Megatron-LM` | 4-NPU Tensor-Parallel Vocab-Parallel Cross-Entropy Loss operator inspired by NVIDIA Megatron-LM onto a 4x Huawei Ascend 910B3 full-mesh HCCS node. |
| 115 | [`l5-ulysses-sp4-alltoall-qkv`](./tasks/l5-ulysses-sp4-alltoall-qkv/instruction.md) | L5 | LLM & Distributed Systems | 4× | 120m | `flashinfer-ai/flashinfer` | 4-NPU DeepSpeed-Ulysses Sequence-Parallel (SP=4) fused head/sequence layout pack + AllToAll + unpack + split-half RoPE. |

</details>

---

## Model Submission & Collaboration

We welcome model providers, research labs, and agent developers who would like to evaluate models or coding agents not currently listed on the leaderboard. If you are interested in submitting a model for official evaluation on our Ascend 910B3 testbed — whether by providing API access or collaborating on standardized runs — please open a **[GitHub Issue](https://github.com/TinyTigerPan/C2A-Kernel-Bench/issues)** to get in touch.

---

## Citation

If you use **C2A-Kernel-Bench** in your research or evaluation pipeline, please cite [our paper](https://arxiv.org/abs/2612.44332).

```bibtex
@misc{c2a_kernel_bench_2026,
  title         = {{C2A-Kernel-Bench}: Benchmarking Continuous Kernel Evolution for {CUDA}-to-{Ascend} Migration},
  author        = {Xianpan Zhou and Yin Zhang and Tao Wu},
  year          = {2026},
  eprint        = {2612.44332},
  archivePrefix = {arXiv},
  primaryClass  = {cs.AI},
  url           = {https://arxiv.org/abs/2612.44332}
}
```
