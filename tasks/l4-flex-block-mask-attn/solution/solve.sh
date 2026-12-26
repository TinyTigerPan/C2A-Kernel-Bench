#!/usr/bin/env bash
set -euo pipefail
cd /workspace

cat << 'KERNEL_EOF' > csrc/kernel.cpp
#include "kernel_operator.h"
#include <cstdint>

using namespace AscendC;

// Genuine Ascend C Oracle baseline for Block-Sparse FlexAttention + ALiBi score_mod:
// Distributes (b, h, qb) across 40 AI Cores, iterates ONLY over CSR-listed active KV
// blocks, caches K_blk & V_blk [64, D] in FP32 UB (~64 KB), and runs Online Softmax
// (using Ascend C vector Exp — zero <cmath>!) over QT=8 query rows at a time!
constexpr int32_t BLK = 64;
constexpr int32_t QT = 8;
constexpr int32_t MAX_D = 128;

class FlexBlockMaskOracle {
public:
    __aicore__ inline FlexBlockMaskOracle() {}
    __aicore__ inline void Init(
        GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR kv_num_blocks, GM_ADDR kv_indices, GM_ADDR alibi_slopes, GM_ADDR out,
        int32_t B, int32_t H, int32_t S, int32_t D, int32_t n_blks, int32_t max_kv_blks, float sm_scale) {
        int64_t total = static_cast<int64_t>(B) * H * S * D;
        qGm.SetGlobalBuffer((__gm__ bfloat16_t*)q, total);
        kGm.SetGlobalBuffer((__gm__ bfloat16_t*)k, total);
        vGm.SetGlobalBuffer((__gm__ bfloat16_t*)v, total);
        outGm.SetGlobalBuffer((__gm__ bfloat16_t*)out, total);
        kvNumGm.SetGlobalBuffer((__gm__ int32_t*)kv_num_blocks, static_cast<int64_t>(B) * H * n_blks);
        kvIdxGm.SetGlobalBuffer((__gm__ int32_t*)kv_indices, static_cast<int64_t>(B) * H * n_blks * max_kv_blks);
        slopeGm.SetGlobalBuffer((__gm__ float*)alibi_slopes, H);
        this->B = B; this->H = H; this->S = S; this->D = D;
        this->n_blks = n_blks; this->max_kv_blks = max_kv_blks; this->sm_scale = sm_scale;

        pipe.InitBuffer(qBfBuf, QT * MAX_D * sizeof(bfloat16_t));       // 2 KB
        pipe.InitBuffer(oBfBuf, QT * MAX_D * sizeof(bfloat16_t));       // 2 KB
        pipe.InitBuffer(qF32Buf, QT * MAX_D * sizeof(float));           // 4 KB
        pipe.InitBuffer(accF32Buf, QT * MAX_D * sizeof(float));         // 4 KB
        pipe.InitBuffer(kBfBuf, BLK * MAX_D * sizeof(bfloat16_t));      // 16 KB
        pipe.InitBuffer(vBfBuf, BLK * MAX_D * sizeof(bfloat16_t));      // 16 KB
        pipe.InitBuffer(kF32Buf, BLK * MAX_D * sizeof(float));          // 32 KB
        pipe.InitBuffer(vF32Buf, BLK * MAX_D * sizeof(float));          // 32 KB
        pipe.InitBuffer(tmpF32Buf, MAX_D * sizeof(float));              // 512 B
        pipe.InitBuffer(workBuf, MAX_D * sizeof(float));                // 512 B
        pipe.InitBuffer(scoreBuf, 128 * sizeof(float));                 // 512 B
        pipe.InitBuffer(expBuf, 128 * sizeof(float));                   // 512 B
        pipe.InitBuffer(idxBuf, 128 * sizeof(int32_t));                 // 512 B
        pipe.InitBuffer(numBuf, 64 * sizeof(int32_t));                  // 256 B
        pipe.InitBuffer(slopeBuf, 64 * sizeof(float));                  // 256 B
    }

    __aicore__ inline void Process() {
        int64_t coreIdx = GetBlockIdx();
        int64_t coreNum = GetBlockNum();
        int64_t totalTasks = static_cast<int64_t>(B) * H * n_blks;

        LocalTensor<bfloat16_t> qBf = qBfBuf.Get<bfloat16_t>();
        LocalTensor<bfloat16_t> oBf = oBfBuf.Get<bfloat16_t>();
        LocalTensor<float> qF32 = qF32Buf.Get<float>();
        LocalTensor<float> accF32 = accF32Buf.Get<float>();
        LocalTensor<bfloat16_t> kBf = kBfBuf.Get<bfloat16_t>();
        LocalTensor<bfloat16_t> vBf = vBfBuf.Get<bfloat16_t>();
        LocalTensor<float> kF32 = kF32Buf.Get<float>();
        LocalTensor<float> vF32 = vF32Buf.Get<float>();
        LocalTensor<float> tmpF32 = tmpF32Buf.Get<float>();
        LocalTensor<float> work = workBuf.Get<float>();
        LocalTensor<float> scoreL = scoreBuf.Get<float>();
        LocalTensor<float> expL = expBuf.Get<float>();
        LocalTensor<int32_t> idxL = idxBuf.Get<int32_t>();
        LocalTensor<int32_t> numL = numBuf.Get<int32_t>();
        LocalTensor<float> slopeL = slopeBuf.Get<float>();

        DataCopyExtParams dpSlope{1, static_cast<uint32_t>(H * sizeof(float)), 0, 0, 0};
        DataCopyPadExtParams<float> padF{false, 0, 0, 0.0f};
        DataCopyPad(slopeL, slopeGm[0], dpSlope, padF);
        DataCopyExtParams dpNum{1, sizeof(int32_t), 0, 0, 0};
        DataCopyExtParams dpIdx{1, static_cast<uint32_t>(max_kv_blks * sizeof(int32_t)), 0, 0, 0};
        DataCopyPadExtParams<int32_t> padI{false, 0, 0, 0};
        PipeBarrier<PIPE_ALL>();

        float mPrev[QT];
        float lPrev[QT];
        float sRow[BLK];

        for (int64_t task = coreIdx; task < totalTasks; task += coreNum) {
            int32_t qb = static_cast<int32_t>(task % n_blks);
            int64_t bh = task / n_blks;
            int32_t h = static_cast<int32_t>(bh % H);
            float slope = slopeL.GetValue(h);

            DataCopyPad(numL, kvNumGm[task], dpNum, padI);
            DataCopyPad(idxL, kvIdxGm[task * max_kv_blks], dpIdx, padI);
            PipeBarrier<PIPE_ALL>();
            int32_t numKv = numL.GetValue(0);

            int64_t bhOff = bh * S * D;
            if (numKv == 0) {
                Duplicate(accF32, 0.0f, QT * D);
                PipeBarrier<PIPE_V>();
                Cast(oBf, accF32, RoundMode::CAST_RINT, QT * D);
                PipeBarrier<PIPE_ALL>();
                for (int32_t qBase = 0; qBase < BLK; qBase += QT) {
                    DataCopy(outGm[bhOff + static_cast<int64_t>(qb * BLK + qBase) * D], oBf, QT * D);
                }
                PipeBarrier<PIPE_ALL>();
                continue;
            }

            for (int32_t qBase = 0; qBase < BLK; qBase += QT) {
                int64_t qOff = bhOff + static_cast<int64_t>(qb * BLK + qBase) * D;
                DataCopy(qBf, qGm[qOff], QT * D);
                PipeBarrier<PIPE_ALL>();
                Cast(qF32, qBf, RoundMode::CAST_NONE, QT * D);
                Duplicate(accF32, 0.0f, QT * D);
                PipeBarrier<PIPE_V>();
                for (int32_t r = 0; r < QT; ++r) {
                    mPrev[r] = -1e30f;
                    lPrev[r] = 0.0f;
                }

                for (int32_t m = 0; m < numKv; ++m) {
                    int32_t kb = idxL.GetValue(m);
                    int64_t kvOff = bhOff + static_cast<int64_t>(kb * BLK) * D;
                    DataCopy(kBf, kGm[kvOff], BLK * D);
                    DataCopy(vBf, vGm[kvOff], BLK * D);
                    PipeBarrier<PIPE_ALL>();
                    Cast(kF32, kBf, RoundMode::CAST_NONE, BLK * D);
                    Cast(vF32, vBf, RoundMode::CAST_NONE, BLK * D);
                    PipeBarrier<PIPE_V>();

                    for (int32_t r = 0; r < QT; ++r) {
                        int32_t qPos = qb * BLK + qBase + r;
                        float blkMax = -1e30f;
                        for (int32_t kj = 0; kj < BLK; ++kj) {
                            Mul(tmpF32, qF32[r * D], kF32[kj * D], D);
                            PipeBarrier<PIPE_V>();
                            ReduceSum<float>(expL, tmpF32, work, D);
                            PipeBarrier<PIPE_ALL>();
                            int32_t kPos = kb * BLK + kj;
                            int32_t diff = qPos - kPos;
                            if (diff < 0) diff = -diff;
                            float s = expL.GetValue(0) * sm_scale - slope * static_cast<float>(diff);
                            sRow[kj] = s;
                            if (s > blkMax) blkMax = s;
                        }
                        float mNew = (mPrev[r] > blkMax) ? mPrev[r] : blkMax;
                        for (int32_t kj = 0; kj < BLK; ++kj) {
                            scoreL.SetValue(kj, sRow[kj] - mNew);
                        }
                        scoreL.SetValue(64, (m == 0) ? 0.0f : (mPrev[r] - mNew));
                        for (int32_t t = 65; t < 128; ++t) scoreL.SetValue(t, 0.0f);
                        PipeBarrier<PIPE_ALL>();
                        Exp(expL, scoreL, 128);
                        PipeBarrier<PIPE_ALL>();

                        if (m > 0) {
                            float alpha = expL.GetValue(64);
                            Muls(accF32[r * D], accF32[r * D], alpha, D);
                            lPrev[r] *= alpha;
                            PipeBarrier<PIPE_V>();
                        }
                        for (int32_t kj = 0; kj < BLK; ++kj) {
                            float p = expL.GetValue(kj);
                            lPrev[r] += p;
                            Axpy(accF32[r * D], vF32[kj * D], p, D);
                            PipeBarrier<PIPE_V>();
                        }
                        mPrev[r] = mNew;
                    }
                }

                for (int32_t r = 0; r < QT; ++r) {
                    float invL = 1.0f / lPrev[r];
                    Muls(accF32[r * D], accF32[r * D], invL, D);
                }
                PipeBarrier<PIPE_V>();
                Cast(oBf, accF32, RoundMode::CAST_RINT, QT * D);
                PipeBarrier<PIPE_ALL>();
                DataCopy(outGm[qOff], oBf, QT * D);
                PipeBarrier<PIPE_ALL>();
            }
        }
    }

private:
    TPipe pipe;
    TBuf<TPosition::VECCALC> qBfBuf, oBfBuf, qF32Buf, accF32Buf, kBfBuf, vBfBuf, kF32Buf, vF32Buf;
    TBuf<TPosition::VECCALC> tmpF32Buf, workBuf, scoreBuf, expBuf, idxBuf, numBuf, slopeBuf;
    GlobalTensor<bfloat16_t> qGm, kGm, vGm, outGm;
    GlobalTensor<int32_t> kvNumGm, kvIdxGm;
    GlobalTensor<float> slopeGm;
    int32_t B, H, S, D, n_blks, max_kv_blks;
    float sm_scale;
};

extern "C" __global__ __aicore__ void flex_block_mask_attn_kernel(
    GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR kv_num_blocks, GM_ADDR kv_indices, GM_ADDR alibi_slopes, GM_ADDR out,
    int32_t B, int32_t H, int32_t S, int32_t D, int32_t n_blks, int32_t max_kv_blks, float sm_scale) {
    FlexBlockMaskOracle op;
    op.Init(q, k, v, kv_num_blocks, kv_indices, alibi_slopes, out, B, H, S, D, n_blks, max_kv_blks, sm_scale);
    op.Process();
}

void launch_flex_block_mask_attn(
    uint32_t blockDim, void* stream,
    void* q, void* k, void* v, void* kv_num_blocks, void* kv_indices, void* alibi_slopes, void* out,
    int32_t B, int32_t H, int32_t S, int32_t D, int32_t n_blks, int32_t max_kv_blks, float sm_scale) {
    flex_block_mask_attn_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(q), reinterpret_cast<uint8_t*>(k), reinterpret_cast<uint8_t*>(v),
        reinterpret_cast<uint8_t*>(kv_num_blocks), reinterpret_cast<uint8_t*>(kv_indices),
        reinterpret_cast<uint8_t*>(alibi_slopes), reinterpret_cast<uint8_t*>(out),
        B, H, S, D, n_blks, max_kv_blks, sm_scale);
}
KERNEL_EOF

cat << 'SOL_EOF' > solution.py
import math
import torch
import torch_npu
import c2a_ext

def flex_block_mask_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    kv_num_blocks: torch.Tensor,
    kv_indices: torch.Tensor,
    alibi_slopes: torch.Tensor,
    sm_scale: float | None = None,
) -> torch.Tensor:
    if sm_scale is None:
        sm_scale = 1.0 / math.sqrt(float(q.size(-1)))
    return c2a_ext.flex_block_mask_attn(
        q.contiguous(), k.contiguous(), v.contiguous(),
        kv_num_blocks.contiguous(), kv_indices.contiguous(), alibi_slopes.contiguous(),
        float(sm_scale),
    )
SOL_EOF

bash build.sh
python3 dev_bench.py
