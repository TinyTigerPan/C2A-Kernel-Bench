#!/usr/bin/env bash
set -euo pipefail
cd /workspace

cat << 'KERNEL_EOF' > csrc/kernel.cpp
#include "kernel_operator.h"
#include <cstdint>

using namespace AscendC;

constexpr int32_t NUM_E = 256;
constexpr int32_t NUM_G = 8;
constexpr int32_t G_SZ = 32;
constexpr int32_t TOPK_G = 4;
constexpr int32_t TOPK = 8;
constexpr int32_t TILE_M = 16;

class MoeGroupedTopkNoauxOracle {
public:
    __aicore__ inline MoeGroupedTopkNoauxOracle() {}
    __aicore__ inline void Init(
        GM_ADDR logits, GM_ADDR bias, GM_ADDR out_w, GM_ADDR out_ids,
        int64_t M, float scaling_factor) {
        logitsGm.SetGlobalBuffer((__gm__ float*)logits, M * NUM_E);
        biasGm.SetGlobalBuffer((__gm__ float*)bias, NUM_E);
        outWGm.SetGlobalBuffer((__gm__ float*)out_w, M * TOPK);
        outIdGm.SetGlobalBuffer((__gm__ int32_t*)out_ids, M * TOPK);
        this->M = M;
        this->scaling = scaling_factor;

        // Total UB ~ 84 KB (well within 192 KB)
        pipe.InitBuffer(inBuf,     TILE_M * NUM_E * sizeof(float));   // 16 KB
        pipe.InitBuffer(tmpBuf,    TILE_M * NUM_E * sizeof(float));   // 16 KB
        pipe.InitBuffer(scoreBuf,  TILE_M * NUM_E * sizeof(float));   // 16 KB
        pipe.InitBuffer(biasedBuf, TILE_M * NUM_E * sizeof(float));   // 16 KB
        pipe.InitBuffer(onesBuf,   TILE_M * NUM_E * sizeof(float));   // 16 KB
        pipe.InitBuffer(biasBuf,   NUM_E * sizeof(float));            // 1 KB
        pipe.InitBuffer(outWBuf,   TILE_M * TOPK * sizeof(float));    // 512 B
        pipe.InitBuffer(outIdBuf,  TILE_M * TOPK * sizeof(int32_t));  // 512 B
    }

    __aicore__ inline void Process() {
        int64_t coreIdx = GetBlockIdx();
        int64_t coreNum = GetBlockNum();
        int64_t chunk = (M + coreNum - 1) / coreNum;
        int64_t m0 = coreIdx * chunk;
        int64_t m1 = m0 + chunk;
        if (m1 > M) m1 = M;
        if (m0 >= m1) return;

        LocalTensor<float> inLoc = inBuf.Get<float>();
        LocalTensor<float> tmpLoc = tmpBuf.Get<float>();
        LocalTensor<float> scoreLoc = scoreBuf.Get<float>();
        LocalTensor<float> biasedLoc = biasedBuf.Get<float>();
        LocalTensor<float> onesLoc = onesBuf.Get<float>();
        LocalTensor<float> biasLoc = biasBuf.Get<float>();
        LocalTensor<float> outWLoc = outWBuf.Get<float>();
        LocalTensor<int32_t> outIdLoc = outIdBuf.Get<int32_t>();

        DataCopy(biasLoc, biasGm[0], NUM_E);
        Duplicate(onesLoc, 1.0f, TILE_M * NUM_E);
        PipeBarrier<PIPE_ALL>();

        for (int64_t m = m0; m < m1; m += TILE_M) {
            int32_t curM = static_cast<int32_t>(m1 - m);
            if (curM > TILE_M) curM = TILE_M;
            int32_t cnt = curM * NUM_E;

            DataCopy(inLoc, logitsGm[m * NUM_E], cnt);
            PipeBarrier<PIPE_ALL>();

            // Vectorized sigmoid: 1 / (1 + exp(-x))
            Muls(tmpLoc, inLoc, -1.0f, cnt);
            PipeBarrier<PIPE_V>();
            Exp(tmpLoc, tmpLoc, cnt);
            PipeBarrier<PIPE_V>();
            Adds(tmpLoc, tmpLoc, 1.0f, cnt);
            PipeBarrier<PIPE_V>();
            Div(scoreLoc, onesLoc, tmpLoc, cnt);
            PipeBarrier<PIPE_V>();

            // Add per-expert bias row-by-row
            for (int32_t r = 0; r < curM; ++r) {
                Add(biasedLoc[r * NUM_E], scoreLoc[r * NUM_E], biasLoc, NUM_E);
            }
            PipeBarrier<PIPE_ALL>();

            __ubuf__ float* bPtrBase = reinterpret_cast<__ubuf__ float*>(biasedLoc.GetPhyAddr());
            __ubuf__ float* sPtrBase = reinterpret_cast<__ubuf__ float*>(scoreLoc.GetPhyAddr());

            for (int32_t r = 0; r < curM; ++r) {
                __ubuf__ float* bRow = bPtrBase + r * NUM_E;
                __ubuf__ float* sRow = sPtrBase + r * NUM_E;

                // Pass 1: find top-2 per group (8 groups of 32)
                float gScore[NUM_G];
                for (int32_t g = 0; g < NUM_G; ++g) {
                    __ubuf__ float* grp = bRow + g * G_SZ;
                    float v1 = -3.4e38f;
                    float v2 = -3.4e38f;
                    for (int32_t j = 0; j < G_SZ; ++j) {
                        float val = grp[j];
                        if (val > v1) {
                            v2 = v1;
                            v1 = val;
                        } else if (val > v2) {
                            v2 = val;
                        }
                    }
                    gScore[g] = v1 + v2;
                }

                // Select top-4 groups (smaller group ID wins ties)
                int32_t topG[TOPK_G];
                int32_t usedG[NUM_G] = {0, 0, 0, 0, 0, 0, 0, 0};
                for (int32_t k = 0; k < TOPK_G; ++k) {
                    float best = -3.4e38f;
                    int32_t bi = -1;
                    for (int32_t g = 0; g < NUM_G; ++g) {
                        if (!usedG[g] && (bi < 0 || gScore[g] > best)) {
                            best = gScore[g];
                            bi = g;
                        }
                    }
                    usedG[bi] = 1;
                    topG[k] = bi;
                }

                // Pass 2: single-pass top-8 insertion scan over the 4 kept groups (128 experts)
                // Order kept groups ascending so smaller expert IDs are visited first -> strict '>' breaks ties by smaller ID!
                float topV[TOPK];
                int32_t topI[TOPK];
                for (int32_t k = 0; k < TOPK; ++k) {
                    topV[k] = -3.4e38f;
                    topI[k] = -1;
                }
                for (int32_t g = 0; g < NUM_G; ++g) {
                    if (!usedG[g]) continue;
                    int32_t gb = g * G_SZ;
                    __ubuf__ float* grp = bRow + gb;
                    for (int32_t j = 0; j < G_SZ; ++j) {
                        float val = grp[j];
                        if (topI[TOPK - 1] < 0 || val > topV[TOPK - 1]) {
                            int32_t pos = TOPK - 1;
                            while (pos > 0 && (topI[pos - 1] < 0 || val > topV[pos - 1])) {
                                topV[pos] = topV[pos - 1];
                                topI[pos] = topI[pos - 1];
                                --pos;
                            }
                            topV[pos] = val;
                            topI[pos] = gb + j;
                        }
                    }
                }

                float selScores[TOPK];
                float denom = 1.0e-20f;
                for (int32_t k = 0; k < TOPK; ++k) {
                    float sc = sRow[topI[k]];
                    selScores[k] = sc;
                    denom += sc;
                }
                float inv = scaling / denom;
                for (int32_t k = 0; k < TOPK; ++k) {
                    outIdLoc.SetValue(r * TOPK + k, topI[k]);
                    outWLoc.SetValue(r * TOPK + k, selScores[k] * inv);
                }
            }
            PipeBarrier<PIPE_ALL>();
            DataCopy(outWGm[m * TOPK], outWLoc, curM * TOPK);
            DataCopy(outIdGm[m * TOPK], outIdLoc, curM * TOPK);
            PipeBarrier<PIPE_ALL>();
        }
    }

private:
    TPipe pipe;
    TBuf<TPosition::VECCALC> inBuf, tmpBuf, scoreBuf, biasedBuf, onesBuf, biasBuf, outWBuf, outIdBuf;
    GlobalTensor<float> logitsGm, biasGm, outWGm;
    GlobalTensor<int32_t> outIdGm;
    int64_t M;
    float scaling;
};

extern "C" __global__ __aicore__ void moe_grouped_topk_noaux_kernel(
    GM_ADDR logits, GM_ADDR bias, GM_ADDR out_w, GM_ADDR out_ids,
    int64_t M, float scaling_factor) {
    MoeGroupedTopkNoauxOracle op;
    op.Init(logits, bias, out_w, out_ids, M, scaling_factor);
    op.Process();
}

void launch_moe_grouped_topk_noaux(
    uint32_t blockDim, void* stream,
    void* logits, void* bias, void* out_w, void* out_ids,
    int64_t M, float scaling_factor) {
    moe_grouped_topk_noaux_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(logits), reinterpret_cast<uint8_t*>(bias),
        reinterpret_cast<uint8_t*>(out_w), reinterpret_cast<uint8_t*>(out_ids),
        M, scaling_factor);
}
KERNEL_EOF

cat << 'SOL_EOF' > solution.py
import torch
import c2a_ext

def moe_grouped_topk_noaux(
    gating_logits: torch.Tensor,
    e_score_correction_bias: torch.Tensor,
    routed_scaling_factor: float = 2.5,
) -> tuple[torch.Tensor, torch.Tensor]:
    return c2a_ext.moe_grouped_topk_noaux(
        gating_logits, e_score_correction_bias, float(routed_scaling_factor)
    )
SOL_EOF

bash build.sh
