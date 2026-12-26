#!/usr/bin/env bash
set -euo pipefail
cd /workspace

cat << 'KERNEL_EOF' > csrc/kernel.cpp
#include "kernel_operator.h"
#include <cstdint>

using namespace AscendC;

// Genuine Ascend C Oracle baseline: tiles 8 draft tree queries together per task
// so prefix KV and tree KV loads are amortized 8x, with fused online-softmax and
// on-the-fly 32-bit packed tree bitmask decoding in UB.
// Leaves massive Cube MatMul + GQA-sharing optimization headroom for agents!
constexpr int32_t Q_BLK = 8;
constexpr int32_t KV_BLK = 16;
constexpr int32_t HEAD_D = 128;
constexpr int32_t MAX_WORDS = 8;

class SpecTreeAttnOracle {
public:
    __aicore__ inline SpecTreeAttnOracle() {}

    __aicore__ inline void Init(
        GM_ADDR q, GM_ADDR k_ctx, GM_ADDR v_ctx, GM_ADDR k_tree, GM_ADDR v_tree,
        GM_ADDR tree_mask_bits, GM_ADDR out,
        int32_t B, int32_t H_q, int32_t H_kv, int32_t S_ctx, int32_t T_tree,
        int32_t D, int32_t n_words, float sm_scale) {
        this->B = B;
        this->H_q = H_q;
        this->H_kv = H_kv;
        this->gqa = H_q / H_kv;
        this->S_ctx = S_ctx;
        this->T_tree = T_tree;
        this->D = D;
        this->n_words = n_words;
        this->sm_scale = sm_scale;
        this->q_blocks = (T_tree + Q_BLK - 1) / Q_BLK;

        int64_t qLen = static_cast<int64_t>(B) * H_q * T_tree * D;
        int64_t ctxLen = static_cast<int64_t>(B) * H_kv * S_ctx * D;
        int64_t treeLen = static_cast<int64_t>(B) * H_kv * T_tree * D;
        int64_t maskLen = static_cast<int64_t>(B) * T_tree * n_words;

        qGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(q), qLen > 0 ? qLen : 1);
        kcGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(k_ctx), ctxLen > 0 ? ctxLen : 1);
        vcGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(v_ctx), ctxLen > 0 ? ctxLen : 1);
        ktGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(k_tree), treeLen > 0 ? treeLen : 1);
        vtGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(v_tree), treeLen > 0 ? treeLen : 1);
        maskGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(tree_mask_bits), maskLen > 0 ? maskLen : 1);
        outGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(out), qLen > 0 ? qLen : 1);

        pipe.InitBuffer(qBf16Buf, Q_BLK * HEAD_D * sizeof(bfloat16_t));
        pipe.InitBuffer(qF32Buf, Q_BLK * HEAD_D * sizeof(float));
        pipe.InitBuffer(accF32Buf, Q_BLK * HEAD_D * sizeof(float));
        pipe.InitBuffer(outBf16Buf, Q_BLK * HEAD_D * sizeof(bfloat16_t));
        pipe.InitBuffer(kBf16Buf, KV_BLK * HEAD_D * sizeof(bfloat16_t));
        pipe.InitBuffer(vBf16Buf, KV_BLK * HEAD_D * sizeof(bfloat16_t));
        pipe.InitBuffer(kF32Buf, KV_BLK * HEAD_D * sizeof(float));
        pipe.InitBuffer(vF32Buf, KV_BLK * HEAD_D * sizeof(float));
        pipe.InitBuffer(tmpBuf, KV_BLK * HEAD_D * sizeof(float));
        pipe.InitBuffer(fold64Buf, KV_BLK * 64 * sizeof(float));
        pipe.InitBuffer(scoresBuf, 64 * sizeof(float));
        pipe.InitBuffer(expInBuf, 64 * sizeof(float));
        pipe.InitBuffer(expOutBuf, 64 * sizeof(float));
        pipe.InitBuffer(maskRowBuf, Q_BLK * MAX_WORDS * sizeof(int32_t));
    }

    __aicore__ inline void Process() {
        int32_t coreIdx = static_cast<int32_t>(GetBlockIdx());
        int32_t numCores = static_cast<int32_t>(GetBlockNum());
        int32_t totalTasks = B * H_q * q_blocks;

        LocalTensor<bfloat16_t> qBf16 = qBf16Buf.Get<bfloat16_t>();
        LocalTensor<float> qF32 = qF32Buf.Get<float>();
        LocalTensor<float> accF32 = accF32Buf.Get<float>();
        LocalTensor<bfloat16_t> outBf16 = outBf16Buf.Get<bfloat16_t>();
        LocalTensor<bfloat16_t> kBf16 = kBf16Buf.Get<bfloat16_t>();
        LocalTensor<bfloat16_t> vBf16 = vBf16Buf.Get<bfloat16_t>();
        LocalTensor<float> kF32 = kF32Buf.Get<float>();
        LocalTensor<float> vF32 = vF32Buf.Get<float>();
        LocalTensor<float> tmp = tmpBuf.Get<float>();
        LocalTensor<float> fold64 = fold64Buf.Get<float>();
        LocalTensor<float> scores = scoresBuf.Get<float>();
        LocalTensor<float> expIn = expInBuf.Get<float>();
        LocalTensor<float> expOut = expOutBuf.Get<float>();
        LocalTensor<int32_t> maskUb = maskRowBuf.Get<int32_t>();

        DataCopyPadExtParams<bfloat16_t> padBf16{false, 0, 0, 0};
        DataCopyPadExtParams<int32_t> padI32{false, 0, 0, 0};

        for (int32_t task = coreIdx; task < totalTasks; task += numCores) {
            int32_t qb = task % q_blocks;
            int32_t bh = task / q_blocks;
            int32_t b = bh / H_q;
            int32_t hq = bh % H_q;
            int32_t hkv = hq / gqa;
            int32_t q0 = qb * Q_BLK;
            int32_t qm = (q0 + Q_BLK <= T_tree) ? Q_BLK : (T_tree - q0);

            int64_t qOff = ((static_cast<int64_t>(b) * H_q + hq) * T_tree + q0) * HEAD_D;
            DataCopyExtParams cpQ{1, static_cast<uint32_t>(qm * HEAD_D * sizeof(bfloat16_t)), 0, 0, 0};
            DataCopyPad(qBf16, qGm[qOff], cpQ, padBf16);
            Duplicate(accF32, 0.0f, qm * HEAD_D);
            Duplicate(expIn, 0.0f, 64);

            // Load bitmask rows for [q0 .. q0+qm-1]
            int64_t mOff = (static_cast<int64_t>(b) * T_tree + q0) * n_words;
            DataCopyExtParams cpM{1, static_cast<uint32_t>(qm * n_words * sizeof(int32_t)), 0, 0, 0};
            DataCopyPad(maskUb, maskGm[mOff], cpM, padI32);
            PipeBarrier<PIPE_ALL>();

            Cast(qF32, qBf16, RoundMode::CAST_NONE, qm * HEAD_D);
            PipeBarrier<PIPE_V>();
            Muls(qF32, qF32, sm_scale, qm * HEAD_D);
            PipeBarrier<PIPE_V>();

            float mArr[Q_BLK];
            float lArr[Q_BLK];
            for (int32_t m = 0; m < qm; ++m) {
                mArr[m] = -1e30f;
                lArr[m] = 0.0f;
            }

            // Phase 1: Context KV (all unmasked, contiguous!)
            int64_t ctxBase = (static_cast<int64_t>(b) * H_kv + hkv) * S_ctx * HEAD_D;
            for (int32_t s0 = 0; s0 < S_ctx; s0 += KV_BLK) {
                int32_t L = (s0 + KV_BLK <= S_ctx) ? KV_BLK : (S_ctx - s0);
                DataCopyExtParams cpKV{1, static_cast<uint32_t>(L * HEAD_D * sizeof(bfloat16_t)), 0, 0, 0};
                DataCopyPad(kBf16, kcGm[ctxBase + static_cast<int64_t>(s0) * HEAD_D], cpKV, padBf16);
                DataCopyPad(vBf16, vcGm[ctxBase + static_cast<int64_t>(s0) * HEAD_D], cpKV, padBf16);
                PipeBarrier<PIPE_ALL>();

                Cast(kF32, kBf16, RoundMode::CAST_NONE, L * HEAD_D);
                Cast(vF32, vBf16, RoundMode::CAST_NONE, L * HEAD_D);
                PipeBarrier<PIPE_V>();

                for (int32_t m = 0; m < qm; ++m) {
                    for (int32_t t = 0; t < L; ++t) {
                        Mul(tmp[t * HEAD_D], kF32[t * HEAD_D], qF32[m * HEAD_D], HEAD_D);
                    }
                    PipeBarrier<PIPE_V>();
                    for (int32_t t = 0; t < L; ++t) {
                        Add(fold64[t * 64], tmp[t * HEAD_D], tmp[t * HEAD_D + 64], 64);
                    }
                    PipeBarrier<PIPE_V>();
                    WholeReduceSum<float>(scores, fold64, 64, L, 1, 1, 8);
                    PipeBarrier<PIPE_ALL>();

                    float blkMax = scores.GetValue(0);
                    for (int32_t t = 1; t < L; ++t) {
                        float sv = scores.GetValue(t);
                        if (sv > blkMax) blkMax = sv;
                    }
                    float mOld = mArr[m];
                    float mNew = (mOld > blkMax) ? mOld : blkMax;
                    expIn.SetValue(0, (mOld > -1e29f) ? (mOld - mNew) : -80.0f);
                    for (int32_t t = 0; t < L; ++t) {
                        expIn.SetValue(1 + t, scores.GetValue(t) - mNew);
                    }
                    PipeBarrier<PIPE_ALL>();
                    Exp(expOut, expIn, 64);
                    PipeBarrier<PIPE_ALL>();

                    float alpha = (mOld > -1e29f) ? expOut.GetValue(0) : 0.0f;
                    float pSum = 0.0f;
                    for (int32_t t = 0; t < L; ++t) {
                        pSum += expOut.GetValue(1 + t);
                    }
                    lArr[m] = lArr[m] * alpha + pSum;
                    mArr[m] = mNew;

                    Muls(accF32[m * HEAD_D], accF32[m * HEAD_D], alpha, HEAD_D);
                    PipeBarrier<PIPE_V>();
                    for (int32_t t = 0; t < L; ++t) {
                        Axpy(accF32[m * HEAD_D], vF32[t * HEAD_D], expOut.GetValue(1 + t), HEAD_D);
                    }
                    PipeBarrier<PIPE_V>();
                }
            }

            // Phase 2: Speculative Tree KV with on-the-fly 32-bit bitmask decoding
            int64_t treeBase = (static_cast<int64_t>(b) * H_kv + hkv) * T_tree * HEAD_D;
            for (int32_t t0 = 0; t0 < T_tree; t0 += KV_BLK) {
                int32_t L = (t0 + KV_BLK <= T_tree) ? KV_BLK : (T_tree - t0);
                DataCopyExtParams cpKV{1, static_cast<uint32_t>(L * HEAD_D * sizeof(bfloat16_t)), 0, 0, 0};
                DataCopyPad(kBf16, ktGm[treeBase + static_cast<int64_t>(t0) * HEAD_D], cpKV, padBf16);
                DataCopyPad(vBf16, vtGm[treeBase + static_cast<int64_t>(t0) * HEAD_D], cpKV, padBf16);
                PipeBarrier<PIPE_ALL>();

                Cast(kF32, kBf16, RoundMode::CAST_NONE, L * HEAD_D);
                Cast(vF32, vBf16, RoundMode::CAST_NONE, L * HEAD_D);
                PipeBarrier<PIPE_V>();

                for (int32_t m = 0; m < qm; ++m) {
                    // Check if any bit in [t0, t0+L) is set for query row m
                    uint32_t allowMask = 0u;
                    for (int32_t j = 0; j < L; ++j) {
                        int32_t col = t0 + j;
                        int32_t w = maskUb.GetValue(m * n_words + (col >> 5));
                        if (((static_cast<uint32_t>(w) >> (col & 31)) & 1u) != 0u) {
                            allowMask |= (1u << j);
                        }
                    }
                    if (allowMask == 0u) continue;

                    for (int32_t t = 0; t < L; ++t) {
                        Mul(tmp[t * HEAD_D], kF32[t * HEAD_D], qF32[m * HEAD_D], HEAD_D);
                    }
                    PipeBarrier<PIPE_V>();
                    for (int32_t t = 0; t < L; ++t) {
                        Add(fold64[t * 64], tmp[t * HEAD_D], tmp[t * HEAD_D + 64], 64);
                    }
                    PipeBarrier<PIPE_V>();
                    WholeReduceSum<float>(scores, fold64, 64, L, 1, 1, 8);
                    PipeBarrier<PIPE_ALL>();

                    float blkMax = -1e30f;
                    for (int32_t t = 0; t < L; ++t) {
                        if ((allowMask >> t) & 1u) {
                            float sv = scores.GetValue(t);
                            if (sv > blkMax) blkMax = sv;
                        }
                    }
                    float mOld = mArr[m];
                    float mNew = (mOld > blkMax) ? mOld : blkMax;
                    expIn.SetValue(0, (mOld > -1e29f) ? (mOld - mNew) : -80.0f);
                    for (int32_t t = 0; t < L; ++t) {
                        if ((allowMask >> t) & 1u) {
                            expIn.SetValue(1 + t, scores.GetValue(t) - mNew);
                        } else {
                            expIn.SetValue(1 + t, -80.0f);
                        }
                    }
                    PipeBarrier<PIPE_ALL>();
                    Exp(expOut, expIn, 64);
                    PipeBarrier<PIPE_ALL>();

                    float alpha = (mOld > -1e29f) ? expOut.GetValue(0) : 0.0f;
                    float pSum = 0.0f;
                    for (int32_t t = 0; t < L; ++t) {
                        if ((allowMask >> t) & 1u) {
                            pSum += expOut.GetValue(1 + t);
                        }
                    }
                    lArr[m] = lArr[m] * alpha + pSum;
                    mArr[m] = mNew;

                    Muls(accF32[m * HEAD_D], accF32[m * HEAD_D], alpha, HEAD_D);
                    PipeBarrier<PIPE_V>();
                    for (int32_t t = 0; t < L; ++t) {
                        if ((allowMask >> t) & 1u) {
                            Axpy(accF32[m * HEAD_D], vF32[t * HEAD_D], expOut.GetValue(1 + t), HEAD_D);
                        }
                    }
                    PipeBarrier<PIPE_V>();
                }
            }

            for (int32_t m = 0; m < qm; ++m) {
                float invL = (lArr[m] > 0.0f) ? (1.0f / lArr[m]) : 0.0f;
                Muls(accF32[m * HEAD_D], accF32[m * HEAD_D], invL, HEAD_D);
            }
            PipeBarrier<PIPE_V>();
            Cast(outBf16, accF32, RoundMode::CAST_RINT, qm * HEAD_D);
            PipeBarrier<PIPE_ALL>();
            DataCopyPad(outGm[qOff], outBf16, cpQ);
            PipeBarrier<PIPE_ALL>();
        }
    }

private:
    TPipe pipe;
    TBuf<TPosition::VECCALC> qBf16Buf, qF32Buf, accF32Buf, outBf16Buf;
    TBuf<TPosition::VECCALC> kBf16Buf, vBf16Buf, kF32Buf, vF32Buf;
    TBuf<TPosition::VECCALC> tmpBuf, fold64Buf, scoresBuf, expInBuf, expOutBuf, maskRowBuf;
    GlobalTensor<bfloat16_t> qGm, kcGm, vcGm, ktGm, vtGm, outGm;
    GlobalTensor<int32_t> maskGm;
    int32_t B, H_q, H_kv, gqa, S_ctx, T_tree, D, n_words, q_blocks;
    float sm_scale;
};

extern "C" __global__ __aicore__ void speculative_tree_verify_attn_kernel(
    GM_ADDR q, GM_ADDR k_ctx, GM_ADDR v_ctx, GM_ADDR k_tree, GM_ADDR v_tree,
    GM_ADDR tree_mask_bits, GM_ADDR out,
    int32_t B, int32_t H_q, int32_t H_kv, int32_t S_ctx, int32_t T_tree,
    int32_t D, int32_t n_words, float sm_scale) {
    SpecTreeAttnOracle op;
    op.Init(q, k_ctx, v_ctx, k_tree, v_tree, tree_mask_bits, out,
            B, H_q, H_kv, S_ctx, T_tree, D, n_words, sm_scale);
    op.Process();
}

void launch_speculative_tree_verify_attn(
    uint32_t blockDim, void* stream,
    void* q, void* k_ctx, void* v_ctx, void* k_tree, void* v_tree,
    void* tree_mask_bits, void* out,
    int32_t B, int32_t H_q, int32_t H_kv, int32_t S_ctx, int32_t T_tree,
    int32_t D, int32_t n_words, float sm_scale) {
    speculative_tree_verify_attn_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(q), reinterpret_cast<uint8_t*>(k_ctx),
        reinterpret_cast<uint8_t*>(v_ctx), reinterpret_cast<uint8_t*>(k_tree),
        reinterpret_cast<uint8_t*>(v_tree), reinterpret_cast<uint8_t*>(tree_mask_bits),
        reinterpret_cast<uint8_t*>(out),
        B, H_q, H_kv, S_ctx, T_tree, D, n_words, sm_scale);
}
KERNEL_EOF

cat << 'SOL_EOF' > solution.py
import torch
import torch_npu
import c2a_ext

def speculative_tree_verify_attn(
    q: torch.Tensor,
    k_ctx: torch.Tensor,
    v_ctx: torch.Tensor,
    k_tree: torch.Tensor,
    v_tree: torch.Tensor,
    tree_mask_bits: torch.Tensor,
    sm_scale: float,
) -> torch.Tensor:
    return c2a_ext.speculative_tree_verify_attn(
        q.contiguous(),
        k_ctx.contiguous(),
        v_ctx.contiguous(),
        k_tree.contiguous(),
        v_tree.contiguous(),
        tree_mask_bits.contiguous(),
        float(sm_scale),
    )
SOL_EOF

bash build.sh
python3 dev_bench.py
