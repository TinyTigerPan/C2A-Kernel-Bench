#!/usr/bin/env bash
set -euo pipefail
cd /workspace

cat << 'KERNEL_EOF' > csrc/kernel.cpp
#include "kernel_operator.h"
#include <cstdint>

using namespace AscendC;

// Super-Fused AlphaFold3/Boltz Pairformer Pair-Update Core on Ascend 910B3:
// Parallelizes (b, i) rows across 40 AI Cores, processes j in tiles of TILE_J=8.
// Computes Outgoing TriMul + Incoming TriMul + 3 LayerNorms + 2 Sigmoid Gates +
// Residual + SwiGLU Pair Transition (w_gate, w_up, SiLU, w_down) + Residual
// completely inside UB without materializing intermediate [B, N, N, C/H] tensors in HBM!
constexpr int32_t MAX_C = 128;
constexpr int32_t MAX_H = 256;
constexpr int32_t TILE_J = 8;
constexpr int32_t TILE_K = 8;
constexpr int32_t TILE_W = 8;

__aicore__ inline void ComputeGatedVec(
    LocalTensor<float>& dst,
    LocalTensor<bfloat16_t>& pBf, LocalTensor<bfloat16_t>& gBf,
    LocalTensor<float>& pF, LocalTensor<float>& gF,
    int32_t count) {
    Cast(pF, pBf, RoundMode::CAST_NONE, count);
    Cast(gF, gBf, RoundMode::CAST_NONE, count);
    PipeBarrier<PIPE_V>();
    Muls(gF, gF, -1.0f, count);
    PipeBarrier<PIPE_V>();
    Exp(gF, gF, count);
    PipeBarrier<PIPE_V>();
    Adds(gF, gF, 1.0f, count);
    PipeBarrier<PIPE_V>();
    Div(dst, pF, gF, count);
    PipeBarrier<PIPE_V>();
}

__aicore__ inline void ComputeSigmoidVec(
    LocalTensor<float>& dst, LocalTensor<bfloat16_t>& srcBf, LocalTensor<float>& tmp, int32_t count) {
    Cast(tmp, srcBf, RoundMode::CAST_NONE, count);
    PipeBarrier<PIPE_V>();
    Muls(tmp, tmp, -1.0f, count);
    PipeBarrier<PIPE_V>();
    Exp(tmp, tmp, count);
    PipeBarrier<PIPE_V>();
    Adds(tmp, tmp, 1.0f, count);
    PipeBarrier<PIPE_V>();
    Duplicate(dst, 1.0f, count);
    PipeBarrier<PIPE_V>();
    Div(dst, dst, tmp, count);
    PipeBarrier<PIPE_V>();
}

__aicore__ inline void LayerNormSingleRow(
    LocalTensor<float> dst, LocalTensor<float> src,
    LocalTensor<float>& lnW, LocalTensor<float>& lnB,
    LocalTensor<float>& s0, LocalTensor<float>& s1, LocalTensor<float>& work,
    int32_t c32, float invC, float eps) {
    ReduceSum<float>(s0, src, work, c32);
    PipeBarrier<PIPE_ALL>();
    float mean = s0.GetValue(0) * invC;
    Adds(dst, src, -mean, c32);
    PipeBarrier<PIPE_V>();
    Mul(s1, dst, dst, c32);
    PipeBarrier<PIPE_V>();
    ReduceSum<float>(s0, s1, work, c32);
    PipeBarrier<PIPE_ALL>();
    float var = s0.GetValue(0) * invC + eps;
    Duplicate(s0, var, 8);
    PipeBarrier<PIPE_V>();
    Rsqrt(s1, s0, 8);
    PipeBarrier<PIPE_ALL>();
    float invStd = s1.GetValue(0);
    invStd = invStd * (1.5f - 0.5f * var * invStd * invStd);
    Muls(dst, dst, invStd, c32);
    PipeBarrier<PIPE_V>();
    Mul(dst, dst, lnW, c32);
    PipeBarrier<PIPE_V>();
    Add(dst, dst, lnB, c32);
    PipeBarrier<PIPE_V>();
}

class BoltzPairformerOracle {
public:
    __aicore__ inline BoltzPairformerOracle() {}

    __aicore__ inline void Init(
        GM_ADDR z,
        GM_ADDR out_ap, GM_ADDR out_ag, GM_ADDR out_bp, GM_ADDR out_bg, GM_ADDR out_g,
        GM_ADDR in_ap,  GM_ADDR in_ag,  GM_ADDR in_bp,  GM_ADDR in_bg,  GM_ADDR in_g,
        GM_ADDR ln_out_w, GM_ADDR ln_out_b,
        GM_ADDR ln_in_w,  GM_ADDR ln_in_b,
        GM_ADDR ln_tr_w,  GM_ADDR ln_tr_b,
        GM_ADDR w_gate, GM_ADDR w_up, GM_ADDR w_down,
        GM_ADDR z_out,
        int64_t B, int64_t N, int64_t C, int64_t H, float eps) {
        int64_t total = B * N * N * C;
        zGm.SetGlobalBuffer((__gm__ bfloat16_t*)z, total);
        outApGm.SetGlobalBuffer((__gm__ bfloat16_t*)out_ap, total);
        outAgGm.SetGlobalBuffer((__gm__ bfloat16_t*)out_ag, total);
        outBpGm.SetGlobalBuffer((__gm__ bfloat16_t*)out_bp, total);
        outBgGm.SetGlobalBuffer((__gm__ bfloat16_t*)out_bg, total);
        outGGm.SetGlobalBuffer((__gm__ bfloat16_t*)out_g, total);
        inApGm.SetGlobalBuffer((__gm__ bfloat16_t*)in_ap, total);
        inAgGm.SetGlobalBuffer((__gm__ bfloat16_t*)in_ag, total);
        inBpGm.SetGlobalBuffer((__gm__ bfloat16_t*)in_bp, total);
        inBgGm.SetGlobalBuffer((__gm__ bfloat16_t*)in_bg, total);
        inGGm.SetGlobalBuffer((__gm__ bfloat16_t*)in_g, total);

        lnOutWGm.SetGlobalBuffer((__gm__ float*)ln_out_w, C);
        lnOutBGm.SetGlobalBuffer((__gm__ float*)ln_out_b, C);
        lnInWGm.SetGlobalBuffer((__gm__ float*)ln_in_w, C);
        lnInBGm.SetGlobalBuffer((__gm__ float*)ln_in_b, C);
        lnTrWGm.SetGlobalBuffer((__gm__ float*)ln_tr_w, C);
        lnTrBGm.SetGlobalBuffer((__gm__ float*)ln_tr_b, C);

        wGateGm.SetGlobalBuffer((__gm__ bfloat16_t*)w_gate, C * H);
        wUpGm.SetGlobalBuffer((__gm__ bfloat16_t*)w_up, C * H);
        wDownGm.SetGlobalBuffer((__gm__ bfloat16_t*)w_down, H * C);
        zOutGm.SetGlobalBuffer((__gm__ bfloat16_t*)z_out, total);

        this->B = B; this->N = N; this->C = C; this->H = H; this->eps = eps;

        int32_t jc = TILE_J * MAX_C;
        int32_t jh = TILE_J * MAX_H;
        pipe.InitBuffer(bf0Buf, jc * sizeof(bfloat16_t));         // 2 KB
        pipe.InitBuffer(bf1Buf, jc * sizeof(bfloat16_t));         // 2 KB
        pipe.InitBuffer(aTileBuf, jc * sizeof(float));            // 4 KB
        pipe.InitBuffer(bTileBuf, jc * sizeof(float));            // 4 KB
        pipe.InitBuffer(tmp0Buf, jc * sizeof(float));             // 4 KB
        pipe.InitBuffer(tmp1Buf, jc * sizeof(float));             // 4 KB
        pipe.InitBuffer(accOutBuf, jc * sizeof(float));           // 4 KB
        pipe.InitBuffer(accInBuf, jc * sizeof(float));            // 4 KB
        pipe.InitBuffer(zMidBuf, jc * sizeof(float));             // 4 KB
        pipe.InitBuffer(hNormBuf, jc * sizeof(float));            // 4 KB
        pipe.InitBuffer(gAccBuf, jh * sizeof(float));             // 8 KB
        pipe.InitBuffer(uAccBuf, jh * sizeof(float));             // 8 KB
        pipe.InitBuffer(wBfBuf, TILE_W * MAX_H * sizeof(bfloat16_t)); // 4 KB
        pipe.InitBuffer(wFBuf,  TILE_W * MAX_H * sizeof(float));      // 8 KB
        pipe.InitBuffer(vecHBuf, MAX_H * sizeof(float));          // 1 KB
        pipe.InitBuffer(lnOutWBuf, MAX_C * sizeof(float));
        pipe.InitBuffer(lnOutBBuf, MAX_C * sizeof(float));
        pipe.InitBuffer(lnInWBuf,  MAX_C * sizeof(float));
        pipe.InitBuffer(lnInBBuf,  MAX_C * sizeof(float));
        pipe.InitBuffer(lnTrWBuf,  MAX_C * sizeof(float));
        pipe.InitBuffer(lnTrBBuf,  MAX_C * sizeof(float));
        pipe.InitBuffer(workBuf,   MAX_C * sizeof(float));
        pipe.InitBuffer(outBfBuf,  jc * sizeof(bfloat16_t));
    }

    __aicore__ inline void Process() {
        int64_t coreIdx = GetBlockIdx();
        int64_t coreNum = GetBlockNum();
        int64_t totalRows = B * N;
        int32_t c32 = static_cast<int32_t>(C);
        int32_t h32 = static_cast<int32_t>(H);
        float invC = 1.0f / static_cast<float>(c32);

        LocalTensor<bfloat16_t> bf0 = bf0Buf.Get<bfloat16_t>();
        LocalTensor<bfloat16_t> bf1 = bf1Buf.Get<bfloat16_t>();
        LocalTensor<float> aTile  = aTileBuf.Get<float>();
        LocalTensor<float> bTile  = bTileBuf.Get<float>();
        LocalTensor<float> tmp0   = tmp0Buf.Get<float>();
        LocalTensor<float> tmp1   = tmp1Buf.Get<float>();
        LocalTensor<float> accOut = accOutBuf.Get<float>();
        LocalTensor<float> accIn  = accInBuf.Get<float>();
        LocalTensor<float> zMid   = zMidBuf.Get<float>();
        LocalTensor<float> hNorm  = hNormBuf.Get<float>();
        LocalTensor<float> gAcc   = gAccBuf.Get<float>();
        LocalTensor<float> uAcc   = uAccBuf.Get<float>();
        LocalTensor<bfloat16_t> wBf = wBfBuf.Get<bfloat16_t>();
        LocalTensor<float> wF     = wFBuf.Get<float>();
        LocalTensor<float> vecH   = vecHBuf.Get<float>();
        LocalTensor<float> lnOutW = lnOutWBuf.Get<float>(), lnOutB = lnOutBBuf.Get<float>();
        LocalTensor<float> lnInW  = lnInWBuf.Get<float>(),  lnInB  = lnInBBuf.Get<float>();
        LocalTensor<float> lnTrW  = lnTrWBuf.Get<float>(),  lnTrB  = lnTrBBuf.Get<float>();
        LocalTensor<float> work   = workBuf.Get<float>();
        LocalTensor<bfloat16_t> outBf = outBfBuf.Get<bfloat16_t>();

        DataCopy(lnOutW, lnOutWGm, c32); DataCopy(lnOutB, lnOutBGm, c32);
        DataCopy(lnInW,  lnInWGm,  c32); DataCopy(lnInB,  lnInBGm,  c32);
        DataCopy(lnTrW,  lnTrWGm,  c32); DataCopy(lnTrB,  lnTrBGm,  c32);
        PipeBarrier<PIPE_ALL>();

        for (int64_t row = coreIdx; row < totalRows; row += coreNum) {
            int64_t b = row / N;
            int64_t i = row % N;
            int64_t bBase = b * N * N * C;
            int64_t iRowBase = bBase + i * N * C;

            for (int64_t j0 = 0; j0 < N; j0 += TILE_J) {
                int32_t curJ = static_cast<int32_t>((j0 + TILE_J <= N) ? TILE_J : (N - j0));
                int32_t jcCnt = curJ * c32;
                int32_t jhCnt = curJ * h32;
                int64_t ijOff = iRowBase + j0 * C;

                Duplicate(accOut, 0.0f, jcCnt);
                Duplicate(accIn,  0.0f, jcCnt);
                PipeBarrier<PIPE_V>();

                // 1. Outgoing Triangle Contraction: sum_k out_a[b,i,k,:] * out_b[b,j,k,:]
                for (int64_t k0 = 0; k0 < N; k0 += TILE_K) {
                    int32_t curK = static_cast<int32_t>((k0 + TILE_K <= N) ? TILE_K : (N - k0));
                    int32_t kcCnt = curK * c32;
                    int64_t aOff = iRowBase + k0 * C;
                    DataCopy(bf0, outApGm[aOff], kcCnt);
                    DataCopy(bf1, outAgGm[aOff], kcCnt);
                    PipeBarrier<PIPE_ALL>();
                    ComputeGatedVec(aTile, bf0, bf1, tmp0, tmp1, kcCnt);

                    for (int32_t tj = 0; tj < curJ; ++tj) {
                        int64_t bOff = bBase + (j0 + tj) * N * C + k0 * C;
                        DataCopy(bf0, outBpGm[bOff], kcCnt);
                        DataCopy(bf1, outBgGm[bOff], kcCnt);
                        PipeBarrier<PIPE_ALL>();
                        ComputeGatedVec(bTile, bf0, bf1, tmp0, tmp1, kcCnt);
                        Mul(tmp0, aTile, bTile, kcCnt);
                        PipeBarrier<PIPE_V>();
                        int32_t accOff = tj * c32;
                        for (int32_t tk = 0; tk < curK; ++tk) {
                            Add(accOut[accOff], accOut[accOff], tmp0[tk * c32], c32);
                            PipeBarrier<PIPE_V>();
                        }
                    }
                }

                // 2. Incoming Triangle Contraction: sum_k in_a[b,k,i,:] * in_b[b,k,j,:]
                for (int64_t k = 0; k < N; ++k) {
                    int64_t kRowBase = bBase + k * N * C;
                    DataCopy(bf0, inApGm[kRowBase + i * C], c32);
                    DataCopy(bf1, inAgGm[kRowBase + i * C], c32);
                    PipeBarrier<PIPE_ALL>();
                    ComputeGatedVec(aTile, bf0, bf1, tmp0, tmp1, c32);

                    DataCopy(bf0, inBpGm[kRowBase + j0 * C], jcCnt);
                    DataCopy(bf1, inBgGm[kRowBase + j0 * C], jcCnt);
                    PipeBarrier<PIPE_ALL>();
                    ComputeGatedVec(bTile, bf0, bf1, tmp0, tmp1, jcCnt);

                    for (int32_t tj = 0; tj < curJ; ++tj) {
                        int32_t off = tj * c32;
                        Mul(tmp0[off], aTile, bTile[off], c32);
                        PipeBarrier<PIPE_V>();
                        Add(accIn[off], accIn[off], tmp0[off], c32);
                        PipeBarrier<PIPE_V>();
                    }
                }

                // 3. Outgoing LayerNorm * sigmoid(out_gate) -> stored into zMid
                DataCopy(bf0, outGGm[ijOff], jcCnt);
                PipeBarrier<PIPE_ALL>();
                ComputeSigmoidVec(tmp0, bf0, tmp1, jcCnt);
                for (int32_t tj = 0; tj < curJ; ++tj) {
                    int32_t off = tj * c32;
                    LayerNormSingleRow(zMid[off], accOut[off], lnOutW, lnOutB, aTile, bTile, work, c32, invC, eps);
                }
                Mul(zMid, zMid, tmp0, jcCnt);
                PipeBarrier<PIPE_V>();

                // 4. Incoming LayerNorm * sigmoid(in_gate), add to zMid + residual z
                DataCopy(bf0, inGGm[ijOff], jcCnt);
                DataCopy(bf1, zGm[ijOff], jcCnt);
                PipeBarrier<PIPE_ALL>();
                ComputeSigmoidVec(tmp0, bf0, tmp1, jcCnt);
                for (int32_t tj = 0; tj < curJ; ++tj) {
                    int32_t off = tj * c32;
                    LayerNormSingleRow(accOut[off], accIn[off], lnInW, lnInB, aTile, bTile, work, c32, invC, eps);
                }
                Mul(accOut, accOut, tmp0, jcCnt);
                Cast(tmp1, bf1, RoundMode::CAST_NONE, jcCnt);
                PipeBarrier<PIPE_V>();
                Add(zMid, zMid, accOut, jcCnt);
                PipeBarrier<PIPE_V>();
                Add(zMid, zMid, tmp1, jcCnt);
                PipeBarrier<PIPE_V>();

                // 5. Transition LayerNorm(zMid) -> hNorm
                for (int32_t tj = 0; tj < curJ; ++tj) {
                    int32_t off = tj * c32;
                    LayerNormSingleRow(hNorm[off], zMid[off], lnTrW, lnTrB, aTile, bTile, work, c32, invC, eps);
                }
                PipeBarrier<PIPE_ALL>();

                // 6. SwiGLU Transition: gAcc = hNorm @ w_gate, uAcc = hNorm @ w_up
                Duplicate(gAcc, 0.0f, jhCnt);
                Duplicate(uAcc, 0.0f, jhCnt);
                PipeBarrier<PIPE_V>();

                for (int32_t c0 = 0; c0 < c32; c0 += TILE_W) {
                    int32_t curW = (c0 + TILE_W <= c32) ? TILE_W : (c32 - c0);
                    int32_t wCnt = curW * h32;
                    // w_gate chunk
                    DataCopy(wBf, wGateGm[static_cast<int64_t>(c0) * H], wCnt);
                    PipeBarrier<PIPE_ALL>();
                    Cast(wF, wBf, RoundMode::CAST_NONE, wCnt);
                    PipeBarrier<PIPE_V>();
                    for (int32_t wc = 0; wc < curW; ++wc) {
                        int32_t cIdx = c0 + wc;
                        int32_t wOff = wc * h32;
                        for (int32_t tj = 0; tj < curJ; ++tj) {
                            float hVal = hNorm.GetValue(tj * c32 + cIdx);
                            Muls(vecH, wF[wOff], hVal, h32);
                            PipeBarrier<PIPE_V>();
                            Add(gAcc[tj * h32], gAcc[tj * h32], vecH, h32);
                            PipeBarrier<PIPE_V>();
                        }
                    }
                    PipeBarrier<PIPE_ALL>();
                    // w_up chunk
                    DataCopy(wBf, wUpGm[static_cast<int64_t>(c0) * H], wCnt);
                    PipeBarrier<PIPE_ALL>();
                    Cast(wF, wBf, RoundMode::CAST_NONE, wCnt);
                    PipeBarrier<PIPE_V>();
                    for (int32_t wc = 0; wc < curW; ++wc) {
                        int32_t cIdx = c0 + wc;
                        int32_t wOff = wc * h32;
                        for (int32_t tj = 0; tj < curJ; ++tj) {
                            float hVal = hNorm.GetValue(tj * c32 + cIdx);
                            Muls(vecH, wF[wOff], hVal, h32);
                            PipeBarrier<PIPE_V>();
                            Add(uAcc[tj * h32], uAcc[tj * h32], vecH, h32);
                            PipeBarrier<PIPE_V>();
                        }
                    }
                    PipeBarrier<PIPE_ALL>();
                }

                // act = silu(gAcc) * uAcc = (gAcc / (1 + exp(-gAcc))) * uAcc -> stored in gAcc
                // Process in chunks of h32 per tj using vecH as scratch
                for (int32_t tj = 0; tj < curJ; ++tj) {
                    int32_t hOff = tj * h32;
                    Muls(vecH, gAcc[hOff], -1.0f, h32);
                    PipeBarrier<PIPE_V>();
                    Exp(vecH, vecH, h32);
                    PipeBarrier<PIPE_V>();
                    Adds(vecH, vecH, 1.0f, h32);
                    PipeBarrier<PIPE_V>();
                    Div(vecH, gAcc[hOff], vecH, h32);
                    PipeBarrier<PIPE_V>();
                    Mul(gAcc[hOff], vecH, uAcc[hOff], h32);
                    PipeBarrier<PIPE_V>();
                }
                PipeBarrier<PIPE_ALL>();

                // 7. Down projection + residual: zMid += gAcc @ w_down
                for (int32_t h0 = 0; h0 < h32; h0 += TILE_W) {
                    int32_t curW = (h0 + TILE_W <= h32) ? TILE_W : (h32 - h0);
                    int32_t wCnt = curW * c32;
                    DataCopy(wBf, wDownGm[static_cast<int64_t>(h0) * C], wCnt);
                    PipeBarrier<PIPE_ALL>();
                    Cast(wF, wBf, RoundMode::CAST_NONE, wCnt);
                    PipeBarrier<PIPE_V>();
                    for (int32_t wh = 0; wh < curW; ++wh) {
                        int32_t hIdx = h0 + wh;
                        int32_t wOff = wh * c32;
                        for (int32_t tj = 0; tj < curJ; ++tj) {
                            float aVal = gAcc.GetValue(tj * h32 + hIdx);
                            Muls(vecH, wF[wOff], aVal, c32);
                            PipeBarrier<PIPE_V>();
                            Add(zMid[tj * c32], zMid[tj * c32], vecH, c32);
                            PipeBarrier<PIPE_V>();
                        }
                    }
                    PipeBarrier<PIPE_ALL>();
                }

                Cast(outBf, zMid, RoundMode::CAST_RINT, jcCnt);
                PipeBarrier<PIPE_ALL>();
                DataCopy(zOutGm[ijOff], outBf, jcCnt);
                PipeBarrier<PIPE_ALL>();
            }
        }
    }

private:
    TPipe pipe;
    TBuf<TPosition::VECCALC> bf0Buf, bf1Buf, aTileBuf, bTileBuf, tmp0Buf, tmp1Buf;
    TBuf<TPosition::VECCALC> accOutBuf, accInBuf, zMidBuf, hNormBuf, gAccBuf, uAccBuf;
    TBuf<TPosition::VECCALC> wBfBuf, wFBuf, vecHBuf;
    TBuf<TPosition::VECCALC> lnOutWBuf, lnOutBBuf, lnInWBuf, lnInBBuf, lnTrWBuf, lnTrBBuf, workBuf, outBfBuf;
    GlobalTensor<bfloat16_t> zGm, outApGm, outAgGm, outBpGm, outBgGm, outGGm;
    GlobalTensor<bfloat16_t> inApGm, inAgGm, inBpGm, inBgGm, inGGm;
    GlobalTensor<bfloat16_t> wGateGm, wUpGm, wDownGm, zOutGm;
    GlobalTensor<float> lnOutWGm, lnOutBGm, lnInWGm, lnInBGm, lnTrWGm, lnTrBGm;
    int64_t B, N, C, H;
    float eps;
};

extern "C" __global__ __aicore__ void boltz_pairformer_block_kernel(
    GM_ADDR z,
    GM_ADDR out_ap, GM_ADDR out_ag, GM_ADDR out_bp, GM_ADDR out_bg, GM_ADDR out_g,
    GM_ADDR in_ap,  GM_ADDR in_ag,  GM_ADDR in_bp,  GM_ADDR in_bg,  GM_ADDR in_g,
    GM_ADDR ln_out_w, GM_ADDR ln_out_b,
    GM_ADDR ln_in_w,  GM_ADDR ln_in_b,
    GM_ADDR ln_tr_w,  GM_ADDR ln_tr_b,
    GM_ADDR w_gate, GM_ADDR w_up, GM_ADDR w_down,
    GM_ADDR z_out,
    int64_t B, int64_t N, int64_t C, int64_t H, float eps) {
    BoltzPairformerOracle op;
    op.Init(z, out_ap, out_ag, out_bp, out_bg, out_g,
            in_ap, in_ag, in_bp, in_bg, in_g,
            ln_out_w, ln_out_b, ln_in_w, ln_in_b, ln_tr_w, ln_tr_b,
            w_gate, w_up, w_down, z_out, B, N, C, H, eps);
    op.Process();
}

void launch_boltz_pairformer_block(
    uint32_t blockDim, void* stream,
    void* z,
    void* out_ap, void* out_ag, void* out_bp, void* out_bg, void* out_g,
    void* in_ap,  void* in_ag,  void* in_bp,  void* in_bg,  void* in_g,
    void* ln_out_w, void* ln_out_b,
    void* ln_in_w,  void* ln_in_b,
    void* ln_tr_w,  void* ln_tr_b,
    void* w_gate, void* w_up, void* w_down,
    void* z_out,
    int64_t B, int64_t N, int64_t C, int64_t H, float eps) {
    boltz_pairformer_block_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(z),
        reinterpret_cast<uint8_t*>(out_ap), reinterpret_cast<uint8_t*>(out_ag),
        reinterpret_cast<uint8_t*>(out_bp), reinterpret_cast<uint8_t*>(out_bg), reinterpret_cast<uint8_t*>(out_g),
        reinterpret_cast<uint8_t*>(in_ap),  reinterpret_cast<uint8_t*>(in_ag),
        reinterpret_cast<uint8_t*>(in_bp),  reinterpret_cast<uint8_t*>(in_bg),  reinterpret_cast<uint8_t*>(in_g),
        reinterpret_cast<uint8_t*>(ln_out_w), reinterpret_cast<uint8_t*>(ln_out_b),
        reinterpret_cast<uint8_t*>(ln_in_w),  reinterpret_cast<uint8_t*>(ln_in_b),
        reinterpret_cast<uint8_t*>(ln_tr_w),  reinterpret_cast<uint8_t*>(ln_tr_b),
        reinterpret_cast<uint8_t*>(w_gate), reinterpret_cast<uint8_t*>(w_up), reinterpret_cast<uint8_t*>(w_down),
        reinterpret_cast<uint8_t*>(z_out), B, N, C, H, eps);
}

KERNEL_EOF

cat << 'SOL_EOF' > solution.py
import torch
import torch_npu
import c2a_ext

def boltz_pairformer_block(
    z: torch.Tensor,
    out_a_proj: torch.Tensor, out_a_gate: torch.Tensor,
    out_b_proj: torch.Tensor, out_b_gate: torch.Tensor, out_gate: torch.Tensor,
    in_a_proj: torch.Tensor,  in_a_gate: torch.Tensor,
    in_b_proj: torch.Tensor,  in_b_gate: torch.Tensor,  in_gate: torch.Tensor,
    ln_out_w: torch.Tensor, ln_out_b: torch.Tensor,
    ln_in_w: torch.Tensor,  ln_in_b: torch.Tensor,
    ln_tr_w: torch.Tensor,  ln_tr_b: torch.Tensor,
    w_gate: torch.Tensor, w_up: torch.Tensor, w_down: torch.Tensor,
    eps: float = 1e-5,
) -> torch.Tensor:
    return c2a_ext.boltz_pairformer_block(
        z,
        out_a_proj, out_a_gate, out_b_proj, out_b_gate, out_gate,
        in_a_proj, in_a_gate, in_b_proj, in_b_gate, in_gate,
        ln_out_w, ln_out_b, ln_in_w, ln_in_b, ln_tr_w, ln_tr_b,
        w_gate, w_up, w_down, float(eps),
    )
SOL_EOF

bash build.sh
python3 dev_bench.py
