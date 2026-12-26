#!/usr/bin/env bash
set -euo pipefail
cd /workspace

cat << 'KERNEL_EOF' > csrc/kernel.cpp
#include "kernel_operator.h"
#include <cstdint>

using namespace AscendC;

constexpr int32_t TILE = 1024;

class AdamWShardOracle {
public:
    __aicore__ inline void Init(
        GM_ADDR grad_shard, GM_ADDR param_in, GM_ADDR m_in, GM_ADDR v_in,
        GM_ADDR param_bf16_out, GM_ADDR param_out, GM_ADDR m_out, GM_ADDR v_out,
        int64_t N_shard, float inv_world, float beta1, float one_minus_beta1,
        float beta2, float one_minus_beta2, float decay_factor,
        float step_size, float inv_sqrt_bc2, float eps) {
        gGm.SetGlobalBuffer((__gm__ bfloat16_t*)grad_shard, N_shard);
        pInGm.SetGlobalBuffer((__gm__ float*)param_in, N_shard);
        mInGm.SetGlobalBuffer((__gm__ float*)m_in, N_shard);
        vInGm.SetGlobalBuffer((__gm__ float*)v_in, N_shard);
        pBf16Gm.SetGlobalBuffer((__gm__ bfloat16_t*)param_bf16_out, N_shard);
        pOutGm.SetGlobalBuffer((__gm__ float*)param_out, N_shard);
        mOutGm.SetGlobalBuffer((__gm__ float*)m_out, N_shard);
        vOutGm.SetGlobalBuffer((__gm__ float*)v_out, N_shard);
        this->N = N_shard;
        this->invWorld = inv_world;
        this->beta1 = beta1;
        this->oneMinusBeta1 = one_minus_beta1;
        this->beta2 = beta2;
        this->oneMinusBeta2 = one_minus_beta2;
        this->decayFactor = decay_factor;
        this->negStepSize = -step_size;
        this->invSqrtBc2 = inv_sqrt_bc2;
        this->eps = eps;

        pipe.InitBuffer(gBfBuf, TILE * sizeof(bfloat16_t));
        pipe.InitBuffer(pBfBuf, TILE * sizeof(bfloat16_t));
        pipe.InitBuffer(gBuf, TILE * sizeof(float));
        pipe.InitBuffer(mBuf, TILE * sizeof(float));
        pipe.InitBuffer(vBuf, TILE * sizeof(float));
        pipe.InitBuffer(pBuf, TILE * sizeof(float));
        pipe.InitBuffer(tmpBuf, TILE * sizeof(float));
    }

    __aicore__ inline void Process() {
        int64_t cid = GetBlockIdx();
        int64_t cnum = GetBlockNum();
        int64_t totalTiles = (N + TILE - 1) / TILE;

        LocalTensor<bfloat16_t> gBf = gBfBuf.Get<bfloat16_t>();
        LocalTensor<bfloat16_t> pBf = pBfBuf.Get<bfloat16_t>();
        LocalTensor<float> g = gBuf.Get<float>();
        LocalTensor<float> m = mBuf.Get<float>();
        LocalTensor<float> v = vBuf.Get<float>();
        LocalTensor<float> p = pBuf.Get<float>();
        LocalTensor<float> tmp = tmpBuf.Get<float>();

        DataCopyPadExtParams<bfloat16_t> bfPp{false, 0, 0, static_cast<bfloat16_t>(0)};
        DataCopyPadExtParams<float> fPp{false, 0, 0, 0.0f};

        for (int64_t t = cid; t < totalTiles; t += cnum) {
            int64_t off = t * TILE;
            int64_t cur = N - off;
            if (cur > TILE) cur = TILE;
            int64_t curAligned = ((cur + 15) / 16) * 16;

            DataCopyExtParams bfCp{1, static_cast<uint32_t>(cur * sizeof(bfloat16_t)), 0, 0, 0};
            DataCopyExtParams fCp{1, static_cast<uint32_t>(cur * sizeof(float)), 0, 0, 0};

            DataCopyPad(gBf, gGm[off], bfCp, bfPp);
            DataCopyPad(m, mInGm[off], fCp, fPp);
            DataCopyPad(v, vInGm[off], fCp, fPp);
            DataCopyPad(p, pInGm[off], fCp, fPp);
            PipeBarrier<PIPE_ALL>();

            Cast(g, gBf, RoundMode::CAST_NONE, curAligned);
            PipeBarrier<PIPE_V>();
            Muls(g, g, invWorld, curAligned);
            PipeBarrier<PIPE_V>();

            // m_new = beta1 * m + (1 - beta1) * g
            Muls(m, m, beta1, curAligned);
            PipeBarrier<PIPE_V>();
            Axpy(m, g, oneMinusBeta1, curAligned);
            PipeBarrier<PIPE_V>();

            // v_new = beta2 * v + (1 - beta2) * g * g
            Mul(tmp, g, g, curAligned);
            Muls(v, v, beta2, curAligned);
            PipeBarrier<PIPE_V>();
            Axpy(v, tmp, oneMinusBeta2, curAligned);
            PipeBarrier<PIPE_ALL>();

            DataCopyPad(mOutGm[off], m, fCp);
            DataCopyPad(vOutGm[off], v, fCp);

            // denom = sqrt(v_new) * inv_sqrt_bc2 + eps
            Sqrt(tmp, v, curAligned);
            PipeBarrier<PIPE_V>();
            Muls(tmp, tmp, invSqrtBc2, curAligned);
            PipeBarrier<PIPE_V>();
            Adds(tmp, tmp, eps, curAligned);
            PipeBarrier<PIPE_V>();

            // upd = m_new / denom
            Div(tmp, m, tmp, curAligned);
            PipeBarrier<PIPE_V>();

            // p_new = p * decay_factor - step_size * upd
            Muls(p, p, decayFactor, curAligned);
            PipeBarrier<PIPE_V>();
            Axpy(p, tmp, negStepSize, curAligned);
            PipeBarrier<PIPE_V>();

            Cast(pBf, p, RoundMode::CAST_RINT, curAligned);
            PipeBarrier<PIPE_ALL>();

            DataCopyPad(pOutGm[off], p, fCp);
            DataCopyPad(pBf16Gm[off], pBf, bfCp);
            PipeBarrier<PIPE_ALL>();
        }
    }
private:
    TPipe pipe;
    TBuf<TPosition::VECCALC> gBfBuf, pBfBuf, gBuf, mBuf, vBuf, pBuf, tmpBuf;
    GlobalTensor<bfloat16_t> gGm, pBf16Gm;
    GlobalTensor<float> pInGm, mInGm, vInGm, pOutGm, mOutGm, vOutGm;
    int64_t N;
    float invWorld, beta1, oneMinusBeta1, beta2, oneMinusBeta2;
    float decayFactor, negStepSize, invSqrtBc2, eps;
};

extern "C" __global__ __aicore__ void adamw_shard_kernel(
    GM_ADDR grad_shard, GM_ADDR param_in, GM_ADDR m_in, GM_ADDR v_in,
    GM_ADDR param_bf16_out, GM_ADDR param_out, GM_ADDR m_out, GM_ADDR v_out,
    int64_t N_shard, float inv_world, float beta1, float one_minus_beta1,
    float beta2, float one_minus_beta2, float decay_factor,
    float step_size, float inv_sqrt_bc2, float eps) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    AdamWShardOracle op;
    op.Init(grad_shard, param_in, m_in, v_in, param_bf16_out, param_out, m_out, v_out,
            N_shard, inv_world, beta1, one_minus_beta1, beta2, one_minus_beta2,
            decay_factor, step_size, inv_sqrt_bc2, eps);
    op.Process();
}

void launch_adamw_shard(uint32_t blockDim, void* stream,
                        void* grad_shard, void* param_in, void* m_in, void* v_in,
                        void* param_bf16_out, void* param_out, void* m_out, void* v_out,
                        int64_t N_shard, float inv_world, float beta1, float one_minus_beta1,
                        float beta2, float one_minus_beta2, float decay_factor,
                        float step_size, float inv_sqrt_bc2, float eps) {
    adamw_shard_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(grad_shard), reinterpret_cast<uint8_t*>(param_in),
        reinterpret_cast<uint8_t*>(m_in), reinterpret_cast<uint8_t*>(v_in),
        reinterpret_cast<uint8_t*>(param_bf16_out), reinterpret_cast<uint8_t*>(param_out),
        reinterpret_cast<uint8_t*>(m_out), reinterpret_cast<uint8_t*>(v_out),
        N_shard, inv_world, beta1, one_minus_beta1, beta2, one_minus_beta2,
        decay_factor, step_size, inv_sqrt_bc2, eps);
}
KERNEL_EOF

cat << 'BIND_EOF' > csrc/binding.cpp
#include <pybind11/pybind11.h>
#include <torch/extension.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include <cmath>
#include <cstdint>
#include <tuple>

void launch_adamw_shard(uint32_t blockDim, void* stream,
                        void* grad_shard, void* param_in, void* m_in, void* v_in,
                        void* param_bf16_out, void* param_out, void* m_out, void* v_out,
                        int64_t N_shard, float inv_world, float beta1, float one_minus_beta1,
                        float beta2, float one_minus_beta2, float decay_factor,
                        float step_size, float inv_sqrt_bc2, float eps);

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor> adamw_shard_op(
    torch::Tensor grad_shard, torch::Tensor param_in, torch::Tensor m_in, torch::Tensor v_in,
    int64_t world_size, double lr, double beta1, double beta2, double eps, double weight_decay, int64_t step) {
    int64_t N_shard = param_in.numel();
    auto param_bf16_out = torch::empty_like(grad_shard);
    auto param_out = torch::empty_like(param_in);
    auto m_out = torch::empty_like(m_in);
    auto v_out = torch::empty_like(v_in);
    if (N_shard == 0) return {param_bf16_out, param_out, m_out, v_out};

    double bc1 = 1.0 - std::pow(beta1, static_cast<double>(step));
    double bc2 = 1.0 - std::pow(beta2, static_cast<double>(step));
    float inv_world = static_cast<float>(1.0 / static_cast<double>(world_size));
    float decay_factor = static_cast<float>(1.0 - lr * weight_decay);
    float step_size = static_cast<float>(lr / bc1);
    float inv_sqrt_bc2 = static_cast<float>(1.0 / std::sqrt(bc2));

    auto stream = c10_npu::getCurrentNPUStream().stream();
    int64_t tiles = (N_shard + 1023) / 1024;
    uint32_t blockDim = static_cast<uint32_t>(std::min<int64_t>(tiles, 40));
    launch_adamw_shard(
        blockDim, stream,
        grad_shard.data_ptr(), param_in.data_ptr(), m_in.data_ptr(), v_in.data_ptr(),
        param_bf16_out.data_ptr(), param_out.data_ptr(), m_out.data_ptr(), v_out.data_ptr(),
        N_shard, inv_world, static_cast<float>(beta1), static_cast<float>(1.0 - beta1),
        static_cast<float>(beta2), static_cast<float>(1.0 - beta2),
        decay_factor, step_size, inv_sqrt_bc2, static_cast<float>(eps));
    return {param_bf16_out, param_out, m_out, v_out};
}

PYBIND11_MODULE(c2a_ext, m) {
    m.def("adamw_shard", &adamw_shard_op, "Fused FP32 Master-Weight AdamW Shard Update");
}
BIND_EOF

cat << 'SOL_EOF' > solution.py
import torch
import torch_npu  # noqa: F401
import torch.distributed as dist
import c2a_ext

def dp4_fused_adamw_reducescatter(
    grad_full: torch.Tensor,
    param_fp32_shard: torch.Tensor,
    exp_avg_shard: torch.Tensor,
    exp_avg_sq_shard: torch.Tensor,
    lr: float = 1e-3,
    beta1: float = 0.9,
    beta2: float = 0.999,
    eps: float = 1e-8,
    weight_decay: float = 0.01,
    step: int = 1,
    group=None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    N_total = grad_full.numel()
    world = dist.get_world_size(group)
    N_shard = N_total // world
    dev = grad_full.device
    if N_total == 0:
        return (
            torch.empty((0,), dtype=grad_full.dtype, device=dev),
            param_fp32_shard.clone(),
            exp_avg_shard.clone(),
            exp_avg_sq_shard.clone(),
        )
    grad_shard = torch.empty((N_shard,), dtype=grad_full.dtype, device=dev)
    dist.reduce_scatter_tensor(grad_shard, grad_full.contiguous(), op=dist.ReduceOp.SUM, group=group)

    p_bf16_shard, p_new, m_new, v_new = c2a_ext.adamw_shard(
        grad_shard,
        param_fp32_shard.contiguous(),
        exp_avg_shard.contiguous(),
        exp_avg_sq_shard.contiguous(),
        int(world),
        float(lr),
        float(beta1),
        float(beta2),
        float(eps),
        float(weight_decay),
        int(step),
    )

    param_bf16_full = torch.empty((N_total,), dtype=torch.bfloat16, device=dev)
    dist.all_gather_into_tensor(param_bf16_full, p_bf16_shard, group=group)
    return param_bf16_full, p_new, m_new, v_new
SOL_EOF

bash build.sh
