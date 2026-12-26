#!/usr/bin/env bash
set -euo pipefail
cd /workspace

cat << 'KERNEL_EOF' > csrc/kernel.cpp
#include "kernel_operator.h"
#include <cstdint>

using namespace AscendC;

constexpr int32_t TILE = 512;

class MoeTopkReduceOracle {
public:
    __aicore__ inline void Init(
        GM_ADDR expert_partial, GM_ADDR topk_weights, GM_ADDR local_sum,
        int64_t M, int64_t K, int64_t H) {
        epGm.SetGlobalBuffer((__gm__ bfloat16_t*)expert_partial, M * K * H);
        wGm.SetGlobalBuffer((__gm__ float*)topk_weights, M * K);
        outGm.SetGlobalBuffer((__gm__ bfloat16_t*)local_sum, M * H);
        this->M = M;
        this->K = K;
        this->H = H;

        pipe.InitBuffer(wBuf, 16 * sizeof(float));
        pipe.InitBuffer(b0Buf, TILE * sizeof(bfloat16_t));
        pipe.InitBuffer(f0Buf, TILE * sizeof(float));
        pipe.InitBuffer(accBuf, TILE * sizeof(float));
    }

    __aicore__ inline void Process() {
        int64_t cid = GetBlockIdx();
        int64_t cnum = GetBlockNum();
        LocalTensor<float> wUb = wBuf.Get<float>();
        LocalTensor<bfloat16_t> b0 = b0Buf.Get<bfloat16_t>();
        LocalTensor<float> f0 = f0Buf.Get<float>();
        LocalTensor<float> acc = accBuf.Get<float>();

        DataCopyExtParams wCp{1, static_cast<uint32_t>(K * sizeof(float)), 0, 0, 0};
        DataCopyPadExtParams<float> wPp{false, 0, 0, 0.0f};

        for (int64_t m = cid; m < M; m += cnum) {
            DataCopyPad(wUb, wGm[m * K], wCp, wPp);
            PipeBarrier<PIPE_ALL>();
            for (int64_t off = 0; off < H; off += TILE) {
                int64_t cur = H - off;
                if (cur > TILE) cur = TILE;
                Duplicate(acc, 0.0f, cur);
                PipeBarrier<PIPE_V>();
                for (int64_t k = 0; k < K; ++k) {
                    float wk = wUb.GetValue(k);
                    DataCopy(b0, epGm[(m * K + k) * H + off], cur);
                    PipeBarrier<PIPE_ALL>();
                    Cast(f0, b0, RoundMode::CAST_NONE, cur);
                    PipeBarrier<PIPE_V>();
                    Axpy(acc, f0, wk, cur);
                    PipeBarrier<PIPE_V>();
                }
                Cast(b0, acc, RoundMode::CAST_RINT, cur);
                PipeBarrier<PIPE_ALL>();
                DataCopy(outGm[m * H + off], b0, cur);
                PipeBarrier<PIPE_ALL>();
            }
        }
    }
private:
    TPipe pipe;
    TBuf<TPosition::VECCALC> wBuf, b0Buf, f0Buf, accBuf;
    GlobalTensor<bfloat16_t> epGm, outGm;
    GlobalTensor<float> wGm;
    int64_t M, K, H;
};

class FusedAddRmsNormOracle {
public:
    __aicore__ inline void Init(
        GM_ADDR ar_in, GM_ADDR residual, GM_ADDR gamma,
        GM_ADDR norm_out, GM_ADDR upd_res,
        int64_t M, int64_t H, float eps) {
        arGm.SetGlobalBuffer((__gm__ bfloat16_t*)ar_in, M * H);
        resGm.SetGlobalBuffer((__gm__ bfloat16_t*)residual, M * H);
        gammaGm.SetGlobalBuffer((__gm__ bfloat16_t*)gamma, H);
        normGm.SetGlobalBuffer((__gm__ bfloat16_t*)norm_out, M * H);
        updGm.SetGlobalBuffer((__gm__ bfloat16_t*)upd_res, M * H);
        this->M = M;
        this->H = H;
        this->eps = eps;

        pipe.InitBuffer(b0Buf, TILE * sizeof(bfloat16_t));
        pipe.InitBuffer(b1Buf, TILE * sizeof(bfloat16_t));
        pipe.InitBuffer(b2Buf, TILE * sizeof(bfloat16_t));
        pipe.InitBuffer(f0Buf, TILE * sizeof(float));
        pipe.InitBuffer(f1Buf, TILE * sizeof(float));
        pipe.InitBuffer(f2Buf, TILE * sizeof(float));
        pipe.InitBuffer(workBuf, TILE * sizeof(float));
    }

    __aicore__ inline void Process() {
        int64_t cid = GetBlockIdx();
        int64_t cnum = GetBlockNum();
        LocalTensor<bfloat16_t> b0 = b0Buf.Get<bfloat16_t>();
        LocalTensor<bfloat16_t> b1 = b1Buf.Get<bfloat16_t>();
        LocalTensor<bfloat16_t> b2 = b2Buf.Get<bfloat16_t>();
        LocalTensor<float> f0 = f0Buf.Get<float>();
        LocalTensor<float> f1 = f1Buf.Get<float>();
        LocalTensor<float> f2 = f2Buf.Get<float>();
        LocalTensor<float> work = workBuf.Get<float>();

        for (int64_t m = cid; m < M; m += cnum) {
            int64_t base = m * H;
            float sq = 0.0f;
            for (int64_t off = 0; off < H; off += TILE) {
                int64_t cur = H - off;
                if (cur > TILE) cur = TILE;
                DataCopy(b0, arGm[base + off], cur);
                DataCopy(b1, resGm[base + off], cur);
                PipeBarrier<PIPE_ALL>();
                Cast(f0, b0, RoundMode::CAST_NONE, cur);
                Cast(f1, b1, RoundMode::CAST_NONE, cur);
                PipeBarrier<PIPE_V>();
                Add(f0, f0, f1, cur);
                PipeBarrier<PIPE_V>();
                Cast(b2, f0, RoundMode::CAST_RINT, cur);
                Mul(f1, f0, f0, cur);
                PipeBarrier<PIPE_ALL>();
                DataCopy(updGm[base + off], b2, cur);
                ReduceSum<float>(f0, f1, work, cur);
                PipeBarrier<PIPE_ALL>();
                sq += f0.GetValue(0);
                PipeBarrier<PIPE_ALL>();
            }
            float ms = sq / static_cast<float>(H) + eps;
            Duplicate(f0, ms, 8);
            PipeBarrier<PIPE_V>();
            Rsqrt(f1, f0, 8);
            PipeBarrier<PIPE_ALL>();
            float rsig = f1.GetValue(0);
            rsig = rsig * (1.5f - 0.5f * ms * rsig * rsig);

            for (int64_t off = 0; off < H; off += TILE) {
                int64_t cur = H - off;
                if (cur > TILE) cur = TILE;
                DataCopy(b0, arGm[base + off], cur);
                DataCopy(b1, resGm[base + off], cur);
                DataCopy(b2, gammaGm[off], cur);
                PipeBarrier<PIPE_ALL>();
                Cast(f0, b0, RoundMode::CAST_NONE, cur);
                Cast(f1, b1, RoundMode::CAST_NONE, cur);
                Cast(f2, b2, RoundMode::CAST_NONE, cur);
                PipeBarrier<PIPE_V>();
                Add(f0, f0, f1, cur);
                PipeBarrier<PIPE_V>();
                Muls(f0, f0, rsig, cur);
                PipeBarrier<PIPE_V>();
                Mul(f0, f0, f2, cur);
                PipeBarrier<PIPE_V>();
                Cast(b0, f0, RoundMode::CAST_RINT, cur);
                PipeBarrier<PIPE_ALL>();
                DataCopy(normGm[base + off], b0, cur);
                PipeBarrier<PIPE_ALL>();
            }
        }
    }
private:
    TPipe pipe;
    TBuf<TPosition::VECCALC> b0Buf, b1Buf, b2Buf, f0Buf, f1Buf, f2Buf, workBuf;
    GlobalTensor<bfloat16_t> arGm, resGm, gammaGm, normGm, updGm;
    int64_t M, H;
    float eps;
};

extern "C" __global__ __aicore__ void moe_topk_reduce_kernel(
    GM_ADDR expert_partial, GM_ADDR topk_weights, GM_ADDR local_sum,
    int64_t M, int64_t K, int64_t H) {
    MoeTopkReduceOracle op;
    op.Init(expert_partial, topk_weights, local_sum, M, K, H);
    op.Process();
}

extern "C" __global__ __aicore__ void fused_add_rmsnorm_kernel(
    GM_ADDR ar_in, GM_ADDR residual, GM_ADDR gamma,
    GM_ADDR norm_out, GM_ADDR upd_res,
    int64_t M, int64_t H, float eps) {
    FusedAddRmsNormOracle op;
    op.Init(ar_in, residual, gamma, norm_out, upd_res, M, H, eps);
    op.Process();
}

void launch_moe_topk_reduce(uint32_t blockDim, void* stream,
                            void* expert_partial, void* topk_weights, void* local_sum,
                            int64_t M, int64_t K, int64_t H) {
    moe_topk_reduce_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(expert_partial), reinterpret_cast<uint8_t*>(topk_weights),
        reinterpret_cast<uint8_t*>(local_sum), M, K, H);
}

void launch_fused_add_rmsnorm(uint32_t blockDim, void* stream,
                              void* ar_in, void* residual, void* gamma,
                              void* norm_out, void* upd_res,
                              int64_t M, int64_t H, float eps) {
    fused_add_rmsnorm_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(ar_in), reinterpret_cast<uint8_t*>(residual),
        reinterpret_cast<uint8_t*>(gamma), reinterpret_cast<uint8_t*>(norm_out),
        reinterpret_cast<uint8_t*>(upd_res), M, H, eps);
}
KERNEL_EOF

cat << 'BIND_EOF' > csrc/binding.cpp
#include <pybind11/pybind11.h>
#include <torch/extension.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include <cstdint>
#include <tuple>

void launch_moe_topk_reduce(uint32_t blockDim, void* stream,
                            void* expert_partial, void* topk_weights, void* local_sum,
                            int64_t M, int64_t K, int64_t H);
void launch_fused_add_rmsnorm(uint32_t blockDim, void* stream,
                              void* ar_in, void* residual, void* gamma,
                              void* norm_out, void* upd_res,
                              int64_t M, int64_t H, float eps);

torch::Tensor moe_topk_reduce_op(torch::Tensor expert_partial, torch::Tensor topk_weights) {
    int64_t M = expert_partial.size(0);
    int64_t K = expert_partial.size(1);
    int64_t H = expert_partial.size(2);
    auto out = torch::empty({M, H}, expert_partial.options());
    if (M == 0) return out;
    auto stream = c10_npu::getCurrentNPUStream().stream();
    uint32_t blockDim = static_cast<uint32_t>(std::min<int64_t>(M, 40));
    launch_moe_topk_reduce(blockDim, stream, expert_partial.data_ptr(), topk_weights.data_ptr(), out.data_ptr(), M, K, H);
    return out;
}

std::tuple<torch::Tensor, torch::Tensor> fused_add_rmsnorm_op(
    torch::Tensor ar_in, torch::Tensor residual, torch::Tensor gamma, double eps) {
    int64_t M = ar_in.size(0);
    int64_t H = ar_in.size(1);
    auto norm_out = torch::empty_like(ar_in);
    auto upd_res = torch::empty_like(ar_in);
    if (M == 0) return {norm_out, upd_res};
    auto stream = c10_npu::getCurrentNPUStream().stream();
    uint32_t blockDim = static_cast<uint32_t>(std::min<int64_t>(M, 40));
    launch_fused_add_rmsnorm(blockDim, stream,
                             ar_in.data_ptr(), residual.data_ptr(), gamma.data_ptr(),
                             norm_out.data_ptr(), upd_res.data_ptr(), M, H, static_cast<float>(eps));
    return {norm_out, upd_res};
}

PYBIND11_MODULE(c2a_ext, m) {
    m.def("moe_topk_reduce", &moe_topk_reduce_op, "MoE Top-K Weighted Reduce");
    m.def("fused_add_rmsnorm", &fused_add_rmsnorm_op, "Fused Residual Add + RMSNorm");
}
BIND_EOF

cat << 'SOL_EOF' > solution.py
import torch
import torch_npu  # noqa: F401
import torch.distributed as dist
import c2a_ext

def tp4_fused_moe_ar_norm(
    expert_partial: torch.Tensor,
    topk_weights: torch.Tensor,
    residual: torch.Tensor,
    gamma: torch.Tensor,
    eps: float = 1e-6,
    group=None,
) -> tuple[torch.Tensor, torch.Tensor]:
    M = expert_partial.size(0)
    H = expert_partial.size(2)
    if M == 0:
        return (
            torch.empty((0, H), dtype=residual.dtype, device=residual.device),
            torch.empty((0, H), dtype=residual.dtype, device=residual.device),
        )
    local_sum = c2a_ext.moe_topk_reduce(expert_partial.contiguous(), topk_weights.contiguous())
    dist.all_reduce(local_sum, op=dist.ReduceOp.SUM, group=group)
    return c2a_ext.fused_add_rmsnorm(local_sum, residual.contiguous(), gamma.contiguous(), float(eps))
SOL_EOF

bash build.sh
