#!/usr/bin/env bash
set -euo pipefail
cd /workspace

cat << 'STEP_EOF' > csrc/step_kernel.cpp
#include "kernel_operator.h"
#include <cstdint>

using namespace AscendC;

constexpr int32_t KV_TILE = 32;
constexpr int32_t MAX_D = 128;
constexpr int32_t EXP_PAD = 40;  // KV_TILE + 8 (multiple of 8)

class RingAttnStepOracle {
public:
    __aicore__ inline void Init(
        GM_ADDR Q, GM_ADDR K, GM_ADDR V,
        GM_ADDR O, GM_ADDR M, GM_ADDR L,
        int64_t BH, int64_t S_q, int64_t S_k, int64_t D, float sm_scale) {
        this->BH = BH;
        this->S_q = S_q;
        this->S_k = S_k;
        this->D = D;
        this->sm_scale = sm_scale;

        qGm.SetGlobalBuffer((__gm__ bfloat16_t*)Q, BH * S_q * D);
        kGm.SetGlobalBuffer((__gm__ bfloat16_t*)K, BH * S_k * D);
        vGm.SetGlobalBuffer((__gm__ bfloat16_t*)V, BH * S_k * D);
        oGm.SetGlobalBuffer((__gm__ float*)O, BH * S_q * D);
        mGm.SetGlobalBuffer((__gm__ float*)M, BH * S_q);
        lGm.SetGlobalBuffer((__gm__ float*)L, BH * S_q);

        pipe.InitBuffer(qBf16Buf, MAX_D * sizeof(bfloat16_t));
        pipe.InitBuffer(qFp32Buf, MAX_D * sizeof(float));
        pipe.InitBuffer(oAccBuf, MAX_D * sizeof(float));
        pipe.InitBuffer(kvBf16Buf, KV_TILE * MAX_D * sizeof(bfloat16_t));
        pipe.InitBuffer(kvFp32Buf, KV_TILE * MAX_D * sizeof(float));
        pipe.InitBuffer(prodBuf, KV_TILE * MAX_D * sizeof(float));
        pipe.InitBuffer(halfBuf, KV_TILE * 64 * sizeof(float));
        pipe.InitBuffer(scoresBuf, KV_TILE * sizeof(float));
        pipe.InitBuffer(expInBuf, EXP_PAD * sizeof(float));
        pipe.InitBuffer(expOutBuf, EXP_PAD * sizeof(float));
        pipe.InitBuffer(scalarBuf, 8 * sizeof(float));
    }

    __aicore__ inline void Process() {
        int64_t cid = GetBlockIdx();
        int64_t cnum = GetBlockNum();
        int64_t totalQ = BH * S_q;
        int32_t dInt = static_cast<int32_t>(D);

        LocalTensor<bfloat16_t> qBf16 = qBf16Buf.Get<bfloat16_t>();
        LocalTensor<float> qFp32 = qFp32Buf.Get<float>();
        LocalTensor<float> oAcc = oAccBuf.Get<float>();
        LocalTensor<bfloat16_t> kvBf16 = kvBf16Buf.Get<bfloat16_t>();
        LocalTensor<float> kvFp32 = kvFp32Buf.Get<float>();
        LocalTensor<float> prod = prodBuf.Get<float>();
        LocalTensor<float> halfUb = halfBuf.Get<float>();
        LocalTensor<float> scores = scoresBuf.Get<float>();
        LocalTensor<float> expIn = expInBuf.Get<float>();
        LocalTensor<float> expOut = expOutBuf.Get<float>();
        LocalTensor<float> scalarUb = scalarBuf.Get<float>();

        DataCopyExtParams oneFloatParams{1, static_cast<uint32_t>(sizeof(float)), 0, 0, 0};
        DataCopyPadExtParams<float> onePadParams{false, 0, 0, 0.0f};

        for (int64_t row = cid; row < totalQ; row += cnum) {
            int64_t bh = row / S_q;

            // Load Q row (pre-scaled by sm_scale), running O, M, L
            DataCopy(qBf16, qGm[row * D], dInt);
            DataCopy(oAcc, oGm[row * D], dInt);
            DataCopyPad(scalarUb, mGm[row], oneFloatParams, onePadParams);
            PipeBarrier<PIPE_ALL>();
            float m_i = scalarUb.GetValue(0);

            DataCopyPad(scalarUb, lGm[row], oneFloatParams, onePadParams);
            Cast(qFp32, qBf16, RoundMode::CAST_NONE, dInt);
            PipeBarrier<PIPE_ALL>();
            float l_i = scalarUb.GetValue(0);
            Muls(qFp32, qFp32, sm_scale, dInt);
            PipeBarrier<PIPE_V>();

            for (int64_t kvStart = 0; kvStart < S_k; kvStart += KV_TILE) {
                int32_t curKv = static_cast<int32_t>(S_k - kvStart);
                if (curKv > KV_TILE) curKv = KV_TILE;
                int32_t kvElems = curKv * dInt;

                // Load K tile -> FP32
                DataCopy(kvBf16, kGm[(bh * S_k + kvStart) * D], kvElems);
                PipeBarrier<PIPE_ALL>();
                Cast(kvFp32, kvBf16, RoundMode::CAST_NONE, kvElems);
                PipeBarrier<PIPE_V>();

                // Vectorized Q @ K_tile^T
                for (int32_t j = 0; j < curKv; ++j) {
                    Mul(prod[j * dInt], qFp32, kvFp32[j * dInt], dInt);
                }
                PipeBarrier<PIPE_V>();

                if (dInt == 64) {
                    WholeReduceSum<float>(scores, prod, 64, curKv, 1, 1, 8);
                } else {
                    for (int32_t j = 0; j < curKv; ++j) {
                        Add(halfUb[j * 64], prod[j * 128], prod[j * 128 + 64], 64);
                    }
                    PipeBarrier<PIPE_V>();
                    WholeReduceSum<float>(scores, halfUb, 64, curKv, 1, 1, 8);
                }
                PipeBarrier<PIPE_ALL>();

                float m_blk = scores.GetValue(0);
                for (int32_t j = 1; j < curKv; ++j) {
                    float s = scores.GetValue(j);
                    if (s > m_blk) m_blk = s;
                }
                float m_new = (m_i > m_blk) ? m_i : m_blk;

                for (int32_t j = 0; j < KV_TILE; ++j) {
                    expIn.SetValue(j, (j < curKv) ? (scores.GetValue(j) - m_new) : -88.0f);
                }
                float oldDiff = (m_i > -1e29f) ? (m_i - m_new) : -88.0f;
                for (int32_t j = KV_TILE; j < EXP_PAD; ++j) {
                    expIn.SetValue(j, oldDiff);
                }
                PipeBarrier<PIPE_ALL>();
                Exp(expOut, expIn, EXP_PAD);
                PipeBarrier<PIPE_ALL>();

                float alphaOld = (m_i > -1e29f) ? expOut.GetValue(KV_TILE) : 0.0f;
                Muls(oAcc, oAcc, alphaOld, dInt);

                // Load V tile -> FP32
                DataCopy(kvBf16, vGm[(bh * S_k + kvStart) * D], kvElems);
                PipeBarrier<PIPE_ALL>();
                Cast(kvFp32, kvBf16, RoundMode::CAST_NONE, kvElems);
                PipeBarrier<PIPE_V>();

                float l_blk = 0.0f;
                for (int32_t j = 0; j < curKv; ++j) {
                    float p = expOut.GetValue(j);
                    l_blk += p;
                    Axpy(oAcc, kvFp32[j * dInt], p, dInt);
                }
                PipeBarrier<PIPE_ALL>();

                l_i = l_i * alphaOld + l_blk;
                m_i = m_new;
            }

            // Store updated O, M, L
            DataCopy(oGm[row * D], oAcc, dInt);
            scalarUb.SetValue(0, m_i);
            PipeBarrier<PIPE_ALL>();
            DataCopyPad(mGm[row], scalarUb, oneFloatParams);
            PipeBarrier<PIPE_ALL>();
            scalarUb.SetValue(0, l_i);
            PipeBarrier<PIPE_ALL>();
            DataCopyPad(lGm[row], scalarUb, oneFloatParams);
            PipeBarrier<PIPE_ALL>();
        }
    }

private:
    TPipe pipe;
    TBuf<TPosition::VECCALC> qBf16Buf, qFp32Buf, oAccBuf, kvBf16Buf, kvFp32Buf;
    TBuf<TPosition::VECCALC> prodBuf, halfBuf, scoresBuf, expInBuf, expOutBuf, scalarBuf;
    GlobalTensor<bfloat16_t> qGm, kGm, vGm;
    GlobalTensor<float> oGm, mGm, lGm;
    int64_t BH, S_q, S_k, D;
    float sm_scale;
};

extern "C" __global__ __aicore__ void ring_attn_step_kernel(
    GM_ADDR Q, GM_ADDR K, GM_ADDR V,
    GM_ADDR O, GM_ADDR M, GM_ADDR L,
    int64_t BH, int64_t S_q, int64_t S_k, int64_t D, float sm_scale) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    RingAttnStepOracle op;
    op.Init(Q, K, V, O, M, L, BH, S_q, S_k, D, sm_scale);
    op.Process();
}

void launch_ring_attn_step(uint32_t blockDim, void* stream,
                           void* Q, void* K, void* V,
                           void* O, void* M, void* L,
                           int64_t BH, int64_t S_q, int64_t S_k, int64_t D, float sm_scale) {
    ring_attn_step_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(Q), reinterpret_cast<uint8_t*>(K), reinterpret_cast<uint8_t*>(V),
        reinterpret_cast<uint8_t*>(O), reinterpret_cast<uint8_t*>(M), reinterpret_cast<uint8_t*>(L),
        BH, S_q, S_k, D, sm_scale);
}
STEP_EOF

cat << 'FIN_EOF' > csrc/finalize_kernel.cpp
#include "kernel_operator.h"
#include <cstdint>

using namespace AscendC;

constexpr int32_t MAX_D = 128;

class RingAttnFinalizeOracle {
public:
    __aicore__ inline void Init(GM_ADDR O, GM_ADDR L, GM_ADDR out_bf16,
                                int64_t total_rows, int64_t D) {
        this->total_rows = total_rows;
        this->D = D;
        oGm.SetGlobalBuffer((__gm__ float*)O, total_rows * D);
        lGm.SetGlobalBuffer((__gm__ float*)L, total_rows);
        outGm.SetGlobalBuffer((__gm__ bfloat16_t*)out_bf16, total_rows * D);

        pipe.InitBuffer(oBuf, MAX_D * sizeof(float));
        pipe.InitBuffer(outBuf, MAX_D * sizeof(bfloat16_t));
        pipe.InitBuffer(scalarBuf, 8 * sizeof(float));
    }

    __aicore__ inline void Process() {
        int64_t cid = GetBlockIdx();
        int64_t cnum = GetBlockNum();
        int32_t dInt = static_cast<int32_t>(D);

        LocalTensor<float> oUb = oBuf.Get<float>();
        LocalTensor<bfloat16_t> outUb = outBuf.Get<bfloat16_t>();
        LocalTensor<float> scalarUb = scalarBuf.Get<float>();

        DataCopyExtParams oneFloatParams{1, static_cast<uint32_t>(sizeof(float)), 0, 0, 0};
        DataCopyPadExtParams<float> onePadParams{false, 0, 0, 0.0f};

        for (int64_t row = cid; row < total_rows; row += cnum) {
            DataCopy(oUb, oGm[row * D], dInt);
            DataCopyPad(scalarUb, lGm[row], oneFloatParams, onePadParams);
            PipeBarrier<PIPE_ALL>();
            float l_i = scalarUb.GetValue(0);
            float invL = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
            Muls(oUb, oUb, invL, dInt);
            PipeBarrier<PIPE_V>();
            Cast(outUb, oUb, RoundMode::CAST_RINT, dInt);
            PipeBarrier<PIPE_ALL>();
            DataCopy(outGm[row * D], outUb, dInt);
            PipeBarrier<PIPE_ALL>();
        }
    }

private:
    TPipe pipe;
    TBuf<TPosition::VECCALC> oBuf, outBuf, scalarBuf;
    GlobalTensor<float> oGm, lGm;
    GlobalTensor<bfloat16_t> outGm;
    int64_t total_rows, D;
};

extern "C" __global__ __aicore__ void ring_attn_finalize_kernel(
    GM_ADDR O, GM_ADDR L, GM_ADDR out_bf16,
    int64_t total_rows, int64_t D) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    RingAttnFinalizeOracle op;
    op.Init(O, L, out_bf16, total_rows, D);
    op.Process();
}

void launch_ring_attn_finalize(uint32_t blockDim, void* stream,
                               void* O, void* L, void* out_bf16,
                               int64_t total_rows, int64_t D) {
    ring_attn_finalize_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(O), reinterpret_cast<uint8_t*>(L), reinterpret_cast<uint8_t*>(out_bf16),
        total_rows, D);
}
FIN_EOF

cat << 'BIND_EOF' > csrc/binding.cpp
#include <pybind11/pybind11.h>
#include <torch/extension.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include <algorithm>
#include <cstdint>

void launch_ring_attn_step(uint32_t blockDim, void* stream,
                           void* Q, void* K, void* V,
                           void* O, void* M, void* L,
                           int64_t BH, int64_t S_q, int64_t S_k, int64_t D, float sm_scale);
void launch_ring_attn_finalize(uint32_t blockDim, void* stream,
                               void* O, void* L, void* out_bf16,
                               int64_t total_rows, int64_t D);

void ring_attn_step_op(torch::Tensor Q, torch::Tensor K, torch::Tensor V,
                       torch::Tensor O, torch::Tensor M, torch::Tensor L, double sm_scale) {
    int64_t BH = Q.size(0) * Q.size(1);
    int64_t S_q = Q.size(2);
    int64_t S_k = K.size(2);
    int64_t D = Q.size(3);
    int64_t totalQ = BH * S_q;
    if (totalQ == 0 || S_k == 0) return;
    uint32_t blockDim = static_cast<uint32_t>(std::min<int64_t>(totalQ, 40));
    auto stream = c10_npu::getCurrentNPUStream().stream();
    launch_ring_attn_step(blockDim, stream,
                          Q.data_ptr(), K.data_ptr(), V.data_ptr(),
                          O.data_ptr(), M.data_ptr(), L.data_ptr(),
                          BH, S_q, S_k, D, static_cast<float>(sm_scale));
}

torch::Tensor ring_attn_finalize_op(torch::Tensor O, torch::Tensor L) {
    auto out = torch::empty(O.sizes(), O.options().dtype(torch::kBFloat16));
    int64_t total_rows = L.numel();
    int64_t D = O.size(-1);
    if (total_rows == 0) return out;
    uint32_t blockDim = static_cast<uint32_t>(std::min<int64_t>(total_rows, 40));
    auto stream = c10_npu::getCurrentNPUStream().stream();
    launch_ring_attn_finalize(blockDim, stream,
                              O.data_ptr(), L.data_ptr(), out.data_ptr(),
                              total_rows, D);
    return out;
}

PYBIND11_MODULE(c2a_ext, m) {
    m.def("ring_attn_step", &ring_attn_step_op, "Ascend C Ring Attention Online-Softmax Step");
    m.def("ring_attn_finalize", &ring_attn_finalize_op, "Ascend C Ring Attention Finalize");
}
BIND_EOF

cat << 'SOL_EOF' > solution.py
import math
import torch
import torch_npu  # noqa: F401
import torch.distributed as dist
import c2a_ext

def tp4_ring_flash_attention(
    q_local: torch.Tensor,
    k_local: torch.Tensor,
    v_local: torch.Tensor,
    sm_scale: float | None = None,
    group=None,
) -> torch.Tensor:
    B, H, S_loc, D = q_local.shape
    if B == 0 or S_loc == 0:
        return torch.empty_like(q_local)
    if sm_scale is None:
        sm_scale = 1.0 / math.sqrt(D)
    world = dist.get_world_size(group)
    k_all = torch.empty((world, B, H, S_loc, D), dtype=k_local.dtype, device=k_local.device)
    v_all = torch.empty((world, B, H, S_loc, D), dtype=v_local.dtype, device=v_local.device)
    dist.all_gather_into_tensor(k_all, k_local, group=group)
    dist.all_gather_into_tensor(v_all, v_local, group=group)

    acc_o = torch.zeros((B, H, S_loc, D), dtype=torch.float32, device=q_local.device)
    lse_m = torch.full((B, H, S_loc), -1e30, dtype=torch.float32, device=q_local.device)
    lse_l = torch.zeros((B, H, S_loc), dtype=torch.float32, device=q_local.device)

    for step in range(world):
        c2a_ext.ring_attn_step(q_local, k_all[step], v_all[step], acc_o, lse_m, lse_l, float(sm_scale))

    return c2a_ext.ring_attn_finalize(acc_o, lse_l)
SOL_EOF

bash build.sh
