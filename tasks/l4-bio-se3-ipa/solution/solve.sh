#!/usr/bin/env bash
set -euo pipefail
cd /workspace

cat << 'KERNEL_EOF' > csrc/kernel.cpp
#include "kernel_operator.h"
#include <cstdint>

using namespace AscendC;

// Clean Ascend C Oracle baseline for SE(3) Invariant Point Attention (Algorithm 22):
// Parallelizes query rows (b, h, i) across 40 AI Cores, streams key/value blocks of TILE_N=16
// with online softmax (zero [B,H,N,N,P_qk,3] HBM materialization!), computes exact rigid transforms
// T_i(q_p), T_j(k_p), T_j(v_p), and T_i^{-1}(P_glob) with vectorized UB Exp/Sqrt/Axpy.
constexpr int32_t TILE_N = 16;
constexpr int32_t MAX_C = 32;
constexpr int32_t MAX_PV = 8;

class Se3IpaOracle {
public:
    __aicore__ inline Se3IpaOracle() {}

    __aicore__ inline void Init(
        GM_ADDR R, GM_ADDR t, GM_ADDR q_s, GM_ADDR k_s, GM_ADDR v_s,
        GM_ADDR q_p, GM_ADDR k_p, GM_ADDR v_p, GM_ADDR pair_bias, GM_ADDR gamma,
        GM_ADDR out_s, GM_ADDR out_p, GM_ADDR out_p_norm,
        int64_t B, int64_t H, int64_t N, int32_t C, int32_t P_qk, int32_t P_v, float w_L) {
        rGm.SetGlobalBuffer((__gm__ float*)R, B * N * 9);
        tGm.SetGlobalBuffer((__gm__ float*)t, B * N * 3);
        qsGm.SetGlobalBuffer((__gm__ float*)q_s, B * H * N * C);
        ksGm.SetGlobalBuffer((__gm__ float*)k_s, B * H * N * C);
        vsGm.SetGlobalBuffer((__gm__ float*)v_s, B * H * N * C);
        qpGm.SetGlobalBuffer((__gm__ float*)q_p, B * H * N * P_qk * 3);
        kpGm.SetGlobalBuffer((__gm__ float*)k_p, B * H * N * P_qk * 3);
        vpGm.SetGlobalBuffer((__gm__ float*)v_p, B * H * N * P_v * 3);
        biasGm.SetGlobalBuffer((__gm__ float*)pair_bias, B * H * N * N);
        gammaGm.SetGlobalBuffer((__gm__ float*)gamma, H);
        outSGm.SetGlobalBuffer((__gm__ float*)out_s, B * H * N * C);
        outPGm.SetGlobalBuffer((__gm__ float*)out_p, B * H * N * P_v * 3);
        outNormGm.SetGlobalBuffer((__gm__ float*)out_p_norm, B * H * N * P_v);

        this->B = B; this->H = H; this->N = N;
        this->C = C; this->Pqk = P_qk; this->Pv = P_v;
        this->wL = w_L;

        pipe.InitBuffer(qsBuf, MAX_C * sizeof(float));
        pipe.InitBuffer(accSBuf, MAX_C * sizeof(float));
        pipe.InitBuffer(ksTileBuf, TILE_N * MAX_C * sizeof(float));
        pipe.InitBuffer(vsTileBuf, TILE_N * MAX_C * sizeof(float));
        pipe.InitBuffer(biasBuf, TILE_N * sizeof(float));
        pipe.InitBuffer(scoreBuf, TILE_N * sizeof(float));
        pipe.InitBuffer(probBuf, TILE_N * sizeof(float));
        pipe.InitBuffer(tmpCBuf, MAX_C * sizeof(float));
        pipe.InitBuffer(workBuf, MAX_C * sizeof(float));
        pipe.InitBuffer(scBuf, 16 * sizeof(float));
        pipe.InitBuffer(outPBuf, MAX_PV * 4 * sizeof(float));
        pipe.InitBuffer(outNormBuf, 16 * sizeof(float));
    }

    __aicore__ inline void Process() {
        int64_t coreIdx = GetBlockIdx();
        int64_t coreNum = GetBlockNum();
        int64_t totalRows = B * H * N;

        LocalTensor<float> qs = qsBuf.Get<float>();
        LocalTensor<float> accS = accSBuf.Get<float>();
        LocalTensor<float> ksTile = ksTileBuf.Get<float>();
        LocalTensor<float> vsTile = vsTileBuf.Get<float>();
        LocalTensor<float> bias = biasBuf.Get<float>();
        LocalTensor<float> score = scoreBuf.Get<float>();
        LocalTensor<float> prob = probBuf.Get<float>();
        LocalTensor<float> tmpC = tmpCBuf.Get<float>();
        LocalTensor<float> work = workBuf.Get<float>();
        LocalTensor<float> sc = scBuf.Get<float>();
        LocalTensor<float> outP = outPBuf.Get<float>();
        LocalTensor<float> outNorm = outNormBuf.Get<float>();

        // invSqrtC = rsqrt(C) via UB Rsqrt
        Duplicate(sc, static_cast<float>(C), 8);
        PipeBarrier<PIPE_V>();
        Rsqrt(work, sc, 8);
        PipeBarrier<PIPE_ALL>();
        float invSqrtC = work.GetValue(0);
        invSqrtC = invSqrtC * (1.5f - 0.5f * static_cast<float>(C) * invSqrtC * invSqrtC);

        float qpGlob[8][3];
        float accP[MAX_PV][3];
        float rjCache[TILE_N][9];
        float tjCache[TILE_N][3];

        for (int64_t row = coreIdx; row < totalRows; row += coreNum) {
            int64_t i = row % N;
            int64_t bh = row / N;
            int64_t h = bh % H;
            int64_t b = bh / H;
            int64_t bhN = bh * N;

            float halfGamma = 0.5f * gammaGm.GetValue(h);

            // Load R_i, t_i
            int64_t riOff = (b * N + i) * 9;
            int64_t tiOff = (b * N + i) * 3;
            float r00 = rGm.GetValue(riOff + 0), r01 = rGm.GetValue(riOff + 1), r02 = rGm.GetValue(riOff + 2);
            float r10 = rGm.GetValue(riOff + 3), r11 = rGm.GetValue(riOff + 4), r12 = rGm.GetValue(riOff + 5);
            float r20 = rGm.GetValue(riOff + 6), r21 = rGm.GetValue(riOff + 7), r22 = rGm.GetValue(riOff + 8);
            float tix = tGm.GetValue(tiOff + 0), tiy = tGm.GetValue(tiOff + 1), tiz = tGm.GetValue(tiOff + 2);

            // Load q_s and scale by 1/sqrt(C)
            DataCopy(qs, qsGm[row * C], C);
            PipeBarrier<PIPE_ALL>();
            Muls(qs, qs, invSqrtC, C);
            Duplicate(accS, 0.0f, C);
            PipeBarrier<PIPE_V>();

            // Transform q_p to global frame
            int64_t qpOff = row * Pqk * 3;
            for (int32_t p = 0; p < Pqk; ++p) {
                float px = qpGm.GetValue(qpOff + p * 3 + 0);
                float py = qpGm.GetValue(qpOff + p * 3 + 1);
                float pz = qpGm.GetValue(qpOff + p * 3 + 2);
                qpGlob[p][0] = r00 * px + r01 * py + r02 * pz + tix;
                qpGlob[p][1] = r10 * px + r11 * py + r12 * pz + tiy;
                qpGlob[p][2] = r20 * px + r21 * py + r22 * pz + tiz;
            }
            for (int32_t p = 0; p < Pv; ++p) {
                accP[p][0] = 0.0f; accP[p][1] = 0.0f; accP[p][2] = 0.0f;
            }

            float mPrev = -1e30f;
            float lPrev = 0.0f;
            int64_t biasRowBase = row * N;

            for (int64_t j0 = 0; j0 < N; j0 += TILE_N) {
                int32_t cnt = static_cast<int32_t>(N - j0);
                if (cnt > TILE_N) cnt = TILE_N;

                // Bulk load K_s, V_s, pair_bias for tile
                DataCopy(ksTile, ksGm[(bhN + j0) * C], cnt * C);
                DataCopy(vsTile, vsGm[(bhN + j0) * C], cnt * C);
                DataCopyExtParams bCp{1, static_cast<uint32_t>(cnt * sizeof(float)), 0, 0, 0};
                DataCopyPadExtParams<float> bPad{false, 0, 0, 0};
                DataCopyPad(bias, biasGm[biasRowBase + j0], bCp, bPad);
                PipeBarrier<PIPE_ALL>();

                float mBlock = -1e30f;
                for (int32_t u = 0; u < cnt; ++u) {
                    int64_t j = j0 + u;
                    // Scalar dot product
                    Mul(tmpC, qs, ksTile[u * C], C);
                    PipeBarrier<PIPE_V>();
                    ReduceSum<float>(sc, tmpC, work, C);
                    PipeBarrier<PIPE_ALL>();
                    float dotS = sc.GetValue(0);

                    // Cache R_j, t_j for reuse in V_p transform
                    int64_t rjOff = (b * N + j) * 9;
                    int64_t tjOff = (b * N + j) * 3;
                    for (int32_t d = 0; d < 9; ++d) rjCache[u][d] = rGm.GetValue(rjOff + d);
                    for (int32_t d = 0; d < 3; ++d) tjCache[u][d] = tGm.GetValue(tjOff + d);

                    // Point squared distance
                    int64_t kpOff = (bhN + j) * Pqk * 3;
                    float distSq = 0.0f;
                    for (int32_t p = 0; p < Pqk; ++p) {
                        float px = kpGm.GetValue(kpOff + p * 3 + 0);
                        float py = kpGm.GetValue(kpOff + p * 3 + 1);
                        float pz = kpGm.GetValue(kpOff + p * 3 + 2);
                        float gx = rjCache[u][0]*px + rjCache[u][1]*py + rjCache[u][2]*pz + tjCache[u][0];
                        float gy = rjCache[u][3]*px + rjCache[u][4]*py + rjCache[u][5]*pz + tjCache[u][1];
                        float gz = rjCache[u][6]*px + rjCache[u][7]*py + rjCache[u][8]*pz + tjCache[u][2];
                        float dx = qpGlob[p][0] - gx;
                        float dy = qpGlob[p][1] - gy;
                        float dz = qpGlob[p][2] - gz;
                        distSq += dx*dx + dy*dy + dz*dz;
                    }

                    float sVal = wL * (dotS + bias.GetValue(u) - halfGamma * distSq);
                    score.SetValue(u, sVal);
                    if (sVal > mBlock) mBlock = sVal;
                }
                for (int32_t u = cnt; u < TILE_N; ++u) score.SetValue(u, -1e30f);
                PipeBarrier<PIPE_ALL>();

                float mNew = (mPrev > mBlock) ? mPrev : mBlock;
                Duplicate(sc, mPrev - mNew, 8);
                PipeBarrier<PIPE_V>();
                Exp(sc, sc, 8);
                PipeBarrier<PIPE_ALL>();
                float rescale = (lPrev == 0.0f) ? 0.0f : sc.GetValue(0);

                Adds(prob, score, -mNew, TILE_N);
                PipeBarrier<PIPE_V>();
                Exp(prob, prob, TILE_N);
                PipeBarrier<PIPE_ALL>();

                float sumBlock = 0.0f;
                for (int32_t u = 0; u < cnt; ++u) sumBlock += prob.GetValue(u);
                lPrev = lPrev * rescale + sumBlock;
                mPrev = mNew;

                // Rescale accumulators
                Muls(accS, accS, rescale, C);
                PipeBarrier<PIPE_V>();
                for (int32_t p = 0; p < Pv; ++p) {
                    accP[p][0] *= rescale;
                    accP[p][1] *= rescale;
                    accP[p][2] *= rescale;
                }

                // Accumulate V_s and global V_p
                for (int32_t u = 0; u < cnt; ++u) {
                    float pr = prob.GetValue(u);
                    Axpy(accS, vsTile[u * C], pr, C);
                    PipeBarrier<PIPE_V>();
                    int64_t vpOff = (bhN + j0 + u) * Pv * 3;
                    for (int32_t p = 0; p < Pv; ++p) {
                        float px = vpGm.GetValue(vpOff + p * 3 + 0);
                        float py = vpGm.GetValue(vpOff + p * 3 + 1);
                        float pz = vpGm.GetValue(vpOff + p * 3 + 2);
                        float gx = rjCache[u][0]*px + rjCache[u][1]*py + rjCache[u][2]*pz + tjCache[u][0];
                        float gy = rjCache[u][3]*px + rjCache[u][4]*py + rjCache[u][5]*pz + tjCache[u][1];
                        float gz = rjCache[u][6]*px + rjCache[u][7]*py + rjCache[u][8]*pz + tjCache[u][2];
                        accP[p][0] += pr * gx;
                        accP[p][1] += pr * gy;
                        accP[p][2] += pr * gz;
                    }
                }
                PipeBarrier<PIPE_ALL>();
            }

            float invL = 1.0f / lPrev;
            Muls(accS, accS, invL, C);
            PipeBarrier<PIPE_ALL>();
            DataCopy(outSGm[row * C], accS, C);

            for (int32_t p = 0; p < Pv; ++p) {
                float dx = accP[p][0] * invL - tix;
                float dy = accP[p][1] * invL - tiy;
                float dz = accP[p][2] * invL - tiz;
                float lx = r00 * dx + r10 * dy + r20 * dz;
                float ly = r01 * dx + r11 * dy + r21 * dz;
                float lz = r02 * dx + r12 * dy + r22 * dz;
                outP.SetValue(p * 3 + 0, lx);
                outP.SetValue(p * 3 + 1, ly);
                outP.SetValue(p * 3 + 2, lz);
                outNorm.SetValue(p, lx*lx + ly*ly + lz*lz + 1e-8f);
            }
            for (int32_t p = Pv; p < 16; ++p) outNorm.SetValue(p, 1.0f);
            PipeBarrier<PIPE_ALL>();
            Sqrt(outNorm, outNorm, 16);
            PipeBarrier<PIPE_ALL>();

            DataCopyExtParams opCp{1, static_cast<uint32_t>(Pv * 3 * sizeof(float)), 0, 0, 0};
            DataCopyPad(outPGm[row * Pv * 3], outP, opCp);
            DataCopyExtParams onCp{1, static_cast<uint32_t>(Pv * sizeof(float)), 0, 0, 0};
            DataCopyPad(outNormGm[row * Pv], outNorm, onCp);
            PipeBarrier<PIPE_ALL>();
        }
    }

private:
    TPipe pipe;
    TBuf<TPosition::VECCALC> qsBuf, accSBuf, ksTileBuf, vsTileBuf;
    TBuf<TPosition::VECCALC> biasBuf, scoreBuf, probBuf, tmpCBuf, workBuf, scBuf, outPBuf, outNormBuf;
    GlobalTensor<float> rGm, tGm, qsGm, ksGm, vsGm, qpGm, kpGm, vpGm, biasGm, gammaGm;
    GlobalTensor<float> outSGm, outPGm, outNormGm;
    int64_t B, H, N;
    int32_t C, Pqk, Pv;
    float wL;
};

extern "C" __global__ __aicore__ void se3_ipa_kernel(
    GM_ADDR R, GM_ADDR t, GM_ADDR q_s, GM_ADDR k_s, GM_ADDR v_s,
    GM_ADDR q_p, GM_ADDR k_p, GM_ADDR v_p, GM_ADDR pair_bias, GM_ADDR gamma,
    GM_ADDR out_s, GM_ADDR out_p, GM_ADDR out_p_norm,
    int64_t B, int64_t H, int64_t N, int32_t C, int32_t P_qk, int32_t P_v, float w_L) {
    Se3IpaOracle op;
    op.Init(R, t, q_s, k_s, v_s, q_p, k_p, v_p, pair_bias, gamma,
            out_s, out_p, out_p_norm, B, H, N, C, P_qk, P_v, w_L);
    op.Process();
}

void launch_se3_ipa(
    uint32_t blockDim, void* stream,
    void* R, void* t, void* q_s, void* k_s, void* v_s,
    void* q_p, void* k_p, void* v_p, void* pair_bias, void* gamma,
    void* out_s, void* out_p, void* out_p_norm,
    int64_t B, int64_t H, int64_t N, int32_t C, int32_t P_qk, int32_t P_v, float w_L) {
    se3_ipa_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(R), reinterpret_cast<uint8_t*>(t),
        reinterpret_cast<uint8_t*>(q_s), reinterpret_cast<uint8_t*>(k_s),
        reinterpret_cast<uint8_t*>(v_s), reinterpret_cast<uint8_t*>(q_p),
        reinterpret_cast<uint8_t*>(k_p), reinterpret_cast<uint8_t*>(v_p),
        reinterpret_cast<uint8_t*>(pair_bias), reinterpret_cast<uint8_t*>(gamma),
        reinterpret_cast<uint8_t*>(out_s), reinterpret_cast<uint8_t*>(out_p),
        reinterpret_cast<uint8_t*>(out_p_norm), B, H, N, C, P_qk, P_v, w_L);
}

KERNEL_EOF

cat << 'SOL_EOF' > solution.py
import torch
import torch_npu
import c2a_ext

def se3_ipa(
    R: torch.Tensor, t: torch.Tensor,
    q_s: torch.Tensor, k_s: torch.Tensor, v_s: torch.Tensor,
    q_p: torch.Tensor, k_p: torch.Tensor, v_p: torch.Tensor,
    pair_bias: torch.Tensor, gamma: torch.Tensor,
    w_L: float = 0.5773502691896257,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return c2a_ext.se3_ipa(R, t, q_s, k_s, v_s, q_p, k_p, v_p, pair_bias, gamma, float(w_L))
SOL_EOF

bash build.sh
python3 dev_bench.py
