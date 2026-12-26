#!/usr/bin/env bash
set -euo pipefail
cd /workspace

cat << 'KERNEL_EOF' > csrc/kernel.cpp
#include "kernel_operator.h"
#include <cstdint>

using namespace AscendC;

// Clean Ascend C Oracle baseline:
// Flash-style Online Softmax over K/V blocks of TILE_N=64 (never materializing [B,H,N,N] probs to HBM),
// fused with pair_bias, additive mask, and sigmoid output gating.
// Leaves headroom for Cube (AIC) QK^T / PV acceleration, multi-query tiling (TILE_Q), and double buffering.
constexpr int32_t TILE_N = 64;
constexpr int32_t MAX_D = 64;

class EvoformerPairAttnOracle {
public:
    __aicore__ inline EvoformerPairAttnOracle() {}

    __aicore__ inline void Init(
        GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR pair_bias, GM_ADDR mask, GM_ADDR gate, GM_ADDR out,
        int64_t B, int64_t H, int64_t N, int64_t D, float scale) {
        int64_t qkvSz = B * H * N * D;
        qGm.SetGlobalBuffer((__gm__ bfloat16_t*)q, qkvSz);
        kGm.SetGlobalBuffer((__gm__ bfloat16_t*)k, qkvSz);
        vGm.SetGlobalBuffer((__gm__ bfloat16_t*)v, qkvSz);
        biasGm.SetGlobalBuffer((__gm__ bfloat16_t*)pair_bias, B * H * N * N);
        maskGm.SetGlobalBuffer((__gm__ float*)mask, B * N);
        gateGm.SetGlobalBuffer((__gm__ bfloat16_t*)gate, qkvSz);
        outGm.SetGlobalBuffer((__gm__ bfloat16_t*)out, qkvSz);

        this->B = B;
        this->H = H;
        this->N = N;
        this->D = D;
        this->scale = scale;

        pipe.InitBuffer(qBfBuf, MAX_D * sizeof(bfloat16_t));
        pipe.InitBuffer(qFBuf, MAX_D * sizeof(float));
        pipe.InitBuffer(accBuf, MAX_D * sizeof(float));
        pipe.InitBuffer(kvBfBuf, TILE_N * MAX_D * sizeof(bfloat16_t));
        pipe.InitBuffer(kvFBuf, TILE_N * MAX_D * sizeof(float));
        pipe.InitBuffer(biasBfBuf, TILE_N * sizeof(bfloat16_t));
        pipe.InitBuffer(maskFBuf, TILE_N * sizeof(float));
        pipe.InitBuffer(scoreBuf, TILE_N * sizeof(float));
        pipe.InitBuffer(probBuf, TILE_N * sizeof(float));
        pipe.InitBuffer(tmpBuf, MAX_D * sizeof(float));
        pipe.InitBuffer(workBuf, MAX_D * sizeof(float));
        pipe.InitBuffer(scalarBuf, 16 * sizeof(float));
    }

    __aicore__ inline void Process() {
        int64_t coreIdx = GetBlockIdx();
        int64_t coreNum = GetBlockNum();
        int64_t totalRows = B * H * N;
        int32_t d32 = static_cast<int32_t>(D);

        LocalTensor<bfloat16_t> qBf = qBfBuf.Get<bfloat16_t>();
        LocalTensor<float> qF = qFBuf.Get<float>();
        LocalTensor<float> acc = accBuf.Get<float>();
        LocalTensor<bfloat16_t> kvBf = kvBfBuf.Get<bfloat16_t>();
        LocalTensor<float> kvF = kvFBuf.Get<float>();
        LocalTensor<bfloat16_t> biasBf = biasBfBuf.Get<bfloat16_t>();
        LocalTensor<float> maskF = maskFBuf.Get<float>();
        LocalTensor<float> score = scoreBuf.Get<float>();
        LocalTensor<float> prob = probBuf.Get<float>();
        LocalTensor<float> tmp = tmpBuf.Get<float>();
        LocalTensor<float> work = workBuf.Get<float>();
        LocalTensor<float> sc = scalarBuf.Get<float>();

        for (int64_t row = coreIdx; row < totalRows; row += coreNum) {
            int64_t i = row % N;
            int64_t bh = row / N;
            int64_t b = bh / H;
            int64_t bhBase = bh * N;
            int64_t qiOff = row * D;
            int64_t biasRowBase = row * N;
            int64_t maskBase = b * N;

            // Load q[b, h, i, :] and pre-scale
            DataCopy(qBf, qGm[qiOff], d32);
            PipeBarrier<PIPE_ALL>();
            Cast(qF, qBf, RoundMode::CAST_NONE, d32);
            PipeBarrier<PIPE_V>();
            Muls(qF, qF, scale, d32);
            Duplicate(acc, 0.0f, d32);
            PipeBarrier<PIPE_V>();

            float mPrev = -1e30f;
            float lPrev = 0.0f;

            for (int64_t j0 = 0; j0 < N; j0 += TILE_N) {
                int32_t cnt = static_cast<int32_t>(N - j0);
                if (cnt > TILE_N) cnt = TILE_N;
                int32_t cntAligned = ((cnt + 7) / 8) * 8;
                int32_t kdCnt = cnt * d32;

                // Load K tile [cnt, D], bias [cnt], mask [cnt]
                DataCopy(kvBf, kGm[(bhBase + j0) * D], kdCnt);
                DataCopyExtParams biasCp{1, static_cast<uint32_t>(cnt * sizeof(bfloat16_t)), 0, 0, 0};
                DataCopyPadExtParams<bfloat16_t> biasPad{false, 0, 0, 0};
                DataCopyPad(biasBf, biasGm[biasRowBase + j0], biasCp, biasPad);
                DataCopyExtParams maskCp{1, static_cast<uint32_t>(cnt * sizeof(float)), 0, 0, 0};
                DataCopyPadExtParams<float> maskPad{false, 0, 0, 0};
                DataCopyPad(maskF, maskGm[maskBase + j0], maskCp, maskPad);
                PipeBarrier<PIPE_ALL>();

                Cast(kvF, kvBf, RoundMode::CAST_NONE, kdCnt);
                Cast(score, biasBf, RoundMode::CAST_NONE, cntAligned);
                PipeBarrier<PIPE_V>();
                Add(score, score, maskF, cntAligned);
                PipeBarrier<PIPE_ALL>();

                // Compute q dot k_t for t = 0..cnt-1
                float mBlock = -1e30f;
                for (int32_t t = 0; t < cnt; ++t) {
                    Mul(tmp, qF, kvF[t * d32], d32);
                    PipeBarrier<PIPE_V>();
                    ReduceSum<float>(sc, tmp, work, d32);
                    PipeBarrier<PIPE_ALL>();
                    float sVal = sc.GetValue(0) + score.GetValue(t);
                    score.SetValue(t, sVal);
                    if (sVal > mBlock) mBlock = sVal;
                }
                for (int32_t t = cnt; t < cntAligned; ++t) {
                    score.SetValue(t, -1e30f);
                }
                PipeBarrier<PIPE_ALL>();

                float mNew = (mPrev > mBlock) ? mPrev : mBlock;
                // Compute rescale = exp(mPrev - mNew)
                Duplicate(sc, mPrev - mNew, 8);
                PipeBarrier<PIPE_V>();
                Exp(sc, sc, 8);
                PipeBarrier<PIPE_ALL>();
                float rescale = (lPrev == 0.0f) ? 0.0f : sc.GetValue(0);

                // Compute prob[t] = exp(score[t] - mNew)
                Adds(prob, score, -mNew, cntAligned);
                PipeBarrier<PIPE_V>();
                Exp(prob, prob, cntAligned);
                PipeBarrier<PIPE_ALL>();
                float blockSum = 0.0f;
                for (int32_t t = 0; t < cnt; ++t) {
                    blockSum += prob.GetValue(t);
                }
                lPrev = lPrev * rescale + blockSum;
                mPrev = mNew;

                // Load V tile [cnt, D] and update acc = acc * rescale + sum_t prob[t] * v_t
                DataCopy(kvBf, vGm[(bhBase + j0) * D], kdCnt);
                PipeBarrier<PIPE_ALL>();
                Cast(kvF, kvBf, RoundMode::CAST_NONE, kdCnt);
                Muls(acc, acc, rescale, d32);
                PipeBarrier<PIPE_V>();
                for (int32_t t = 0; t < cnt; ++t) {
                    float pt = prob.GetValue(t);
                    Axpy(acc, kvF[t * d32], pt, d32);
                    PipeBarrier<PIPE_V>();
                }
                PipeBarrier<PIPE_ALL>();
            }

            // Normalize acc by 1/lPrev, apply sigmoid(gate), store out
            float invL = 1.0f / lPrev;
            Muls(acc, acc, invL, d32);
            DataCopy(qBf, gateGm[qiOff], d32);
            PipeBarrier<PIPE_ALL>();
            Cast(qF, qBf, RoundMode::CAST_NONE, d32);
            PipeBarrier<PIPE_V>();
            Muls(qF, qF, -1.0f, d32);
            PipeBarrier<PIPE_V>();
            Exp(qF, qF, d32);
            PipeBarrier<PIPE_V>();
            Adds(qF, qF, 1.0f, d32);
            PipeBarrier<PIPE_V>();
            Div(acc, acc, qF, d32);
            PipeBarrier<PIPE_V>();
            Cast(qBf, acc, RoundMode::CAST_RINT, d32);
            PipeBarrier<PIPE_ALL>();
            DataCopy(outGm[qiOff], qBf, d32);
            PipeBarrier<PIPE_ALL>();
        }
    }

private:
    TPipe pipe;
    TBuf<TPosition::VECCALC> qBfBuf, qFBuf, accBuf, kvBfBuf, kvFBuf;
    TBuf<TPosition::VECCALC> biasBfBuf, maskFBuf, scoreBuf, probBuf, tmpBuf, workBuf, scalarBuf;
    GlobalTensor<bfloat16_t> qGm, kGm, vGm, biasGm, gateGm, outGm;
    GlobalTensor<float> maskGm;
    int64_t B, H, N, D;
    float scale;
};

extern "C" __global__ __aicore__ void evoformer_pair_attn_kernel(
    GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR pair_bias, GM_ADDR mask, GM_ADDR gate, GM_ADDR out,
    int64_t B, int64_t H, int64_t N, int64_t D, float scale) {
    EvoformerPairAttnOracle op;
    op.Init(q, k, v, pair_bias, mask, gate, out, B, H, N, D, scale);
    op.Process();
}

void launch_evoformer_pair_attn(
    uint32_t blockDim, void* stream,
    void* q, void* k, void* v, void* pair_bias, void* mask, void* gate, void* out,
    int64_t B, int64_t H, int64_t N, int64_t D, float scale) {
    evoformer_pair_attn_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(q), reinterpret_cast<uint8_t*>(k),
        reinterpret_cast<uint8_t*>(v), reinterpret_cast<uint8_t*>(pair_bias),
        reinterpret_cast<uint8_t*>(mask), reinterpret_cast<uint8_t*>(gate),
        reinterpret_cast<uint8_t*>(out), B, H, N, D, scale);
}

KERNEL_EOF

cat << 'SOL_EOF' > solution.py
import math
import torch
import torch_npu
import c2a_ext

def evoformer_pair_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    pair_bias: torch.Tensor,
    mask: torch.Tensor,
    gate: torch.Tensor,
    scale: float | None = None,
) -> torch.Tensor:
    if scale is None:
        scale = 1.0 / math.sqrt(q.size(-1))
    return c2a_ext.evoformer_pair_attn(q, k, v, pair_bias, mask, gate, float(scale))
SOL_EOF

bash build.sh
python3 dev_bench.py
