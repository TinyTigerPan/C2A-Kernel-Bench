#!/usr/bin/env bash
set -euo pipefail
cd /workspace

cat << 'KERNEL_EOF' > csrc/kernel.cpp
#include "kernel_operator.h"
#include <cstdint>

using namespace AscendC;

constexpr int32_t D_DIM = 128;
constexpr int32_t CT = 2;
constexpr int32_t CY = 4;
constexpr int32_t CX = 4;
constexpr int32_t CUB = 32;
constexpr int32_t MAX_TOPK = 64;
constexpr float INV_SQRT_128 = 0.08838834764831845f;

// Kernel 1: Pack 6D [B, H, T, Y, X, 128] -> cuboid-contiguous [BH, M, 32, 128] + FP32 cuboid mean pool
class VsaPackPoolOracle {
public:
    __aicore__ inline void Init(
        GM_ADDR q, GM_ADDR k, GM_ADDR v,
        GM_ADDR q_cub, GM_ADDR k_cub, GM_ADDR v_cub,
        GM_ADDR q_pool, GM_ADDR k_pool,
        int64_t BH, int64_t T, int64_t Y, int64_t X,
        int64_t NT, int64_t NY, int64_t NX) {
        int64_t N = T * Y * X;
        int64_t M = NT * NY * NX;
        qGm.SetGlobalBuffer((__gm__ bfloat16_t*)q, BH * N * D_DIM);
        kGm.SetGlobalBuffer((__gm__ bfloat16_t*)k, BH * N * D_DIM);
        vGm.SetGlobalBuffer((__gm__ bfloat16_t*)v, BH * N * D_DIM);
        qcGm.SetGlobalBuffer((__gm__ bfloat16_t*)q_cub, BH * M * CUB * D_DIM);
        kcGm.SetGlobalBuffer((__gm__ bfloat16_t*)k_cub, BH * M * CUB * D_DIM);
        vcGm.SetGlobalBuffer((__gm__ bfloat16_t*)v_cub, BH * M * CUB * D_DIM);
        qpGm.SetGlobalBuffer((__gm__ float*)q_pool, BH * M * D_DIM);
        kpGm.SetGlobalBuffer((__gm__ float*)k_pool, BH * M * D_DIM);
        this->BH = BH; this->T = T; this->Y = Y; this->X = X;
        this->NT = NT; this->NY = NY; this->NX = NX; this->M = M;

        pipe.InitBuffer(stripBf16Buf, CX * D_DIM * sizeof(bfloat16_t)); // 1 KB
        pipe.InitBuffer(stripF32Buf,  CX * D_DIM * sizeof(float));      // 2 KB
        pipe.InitBuffer(accBuf,       D_DIM * sizeof(float));           // 512 B
    }

    __aicore__ inline void PackAndPoolOne(
        GlobalTensor<bfloat16_t>& srcGm,
        GlobalTensor<bfloat16_t>& cubGm,
        GlobalTensor<float>& poolGm,
        bool doPool,
        int64_t bh, int64_t c, int64_t tb, int64_t yb, int64_t xb,
        LocalTensor<bfloat16_t>& sBf16,
        LocalTensor<float>& sF32,
        LocalTensor<float>& acc) {
        if (doPool) {
            Duplicate(acc, 0.0f, D_DIM);
            PipeBarrier<PIPE_V>();
        }
        int64_t bh_off = bh * T * Y * X;
        int64_t cub_base = (bh * M + c) * CUB;
        for (int64_t dt = 0; dt < CT; ++dt) {
            int64_t t = tb * CT + dt;
            for (int64_t dy = 0; dy < CY; ++dy) {
                int64_t y = yb * CY + dy;
                int64_t src_tok = bh_off + (t * Y + y) * X + xb * CX;
                int64_t dst_tok = cub_base + (dt * CY + dy) * CX;
                DataCopy(sBf16, srcGm[src_tok * D_DIM], CX * D_DIM);
                PipeBarrier<PIPE_ALL>();
                DataCopy(cubGm[dst_tok * D_DIM], sBf16, CX * D_DIM);
                if (doPool) {
                    Cast(sF32, sBf16, RoundMode::CAST_NONE, CX * D_DIM);
                    PipeBarrier<PIPE_V>();
                    for (int32_t dx = 0; dx < CX; ++dx) {
                        Add(acc, acc, sF32[dx * D_DIM], D_DIM);
                        PipeBarrier<PIPE_V>();
                    }
                }
                PipeBarrier<PIPE_ALL>();
            }
        }
        if (doPool) {
            Muls(acc, acc, 1.0f / 32.0f, D_DIM);
            PipeBarrier<PIPE_ALL>();
            DataCopy(poolGm[(bh * M + c) * D_DIM], acc, D_DIM);
            PipeBarrier<PIPE_ALL>();
        }
    }

    __aicore__ inline void Process() {
        int64_t cid = GetBlockIdx();
        int64_t cnum = GetBlockNum();
        int64_t total = BH * M;
        LocalTensor<bfloat16_t> sBf16 = stripBf16Buf.Get<bfloat16_t>();
        LocalTensor<float> sF32 = stripF32Buf.Get<float>();
        LocalTensor<float> acc = accBuf.Get<float>();
        for (int64_t tid = cid; tid < total; tid += cnum) {
            int64_t bh = tid / M;
            int64_t c  = tid % M;
            int64_t tb = c / (NY * NX);
            int64_t rem = c % (NY * NX);
            int64_t yb = rem / NX;
            int64_t xb = rem % NX;
            PackAndPoolOne(qGm, qcGm, qpGm, true,  bh, c, tb, yb, xb, sBf16, sF32, acc);
            PackAndPoolOne(kGm, kcGm, kpGm, true,  bh, c, tb, yb, xb, sBf16, sF32, acc);
            PackAndPoolOne(vGm, vcGm, kpGm, false, bh, c, tb, yb, xb, sBf16, sF32, acc);
        }
    }

private:
    TPipe pipe;
    TBuf<TPosition::VECCALC> stripBf16Buf, stripF32Buf, accBuf;
    GlobalTensor<bfloat16_t> qGm, kGm, vGm, qcGm, kcGm, vcGm;
    GlobalTensor<float> qpGm, kpGm;
    int64_t BH, T, Y, X, NT, NY, NX, M;
};

// Kernel 2: Cuboid-level FP32 Top-K routing (deterministic tie-break) + online softmax attention + 6D scatter
class VsaRouteAttnOracle {
public:
    __aicore__ inline void Init(
        GM_ADDR q_cub, GM_ADDR k_cub, GM_ADDR v_cub,
        GM_ADDR q_pool, GM_ADDR k_pool, GM_ADDR out,
        int64_t BH, int64_t T, int64_t Y, int64_t X,
        int64_t NT, int64_t NY, int64_t NX, int64_t K_eff) {
        int64_t N = T * Y * X;
        int64_t M = NT * NY * NX;
        qcGm.SetGlobalBuffer((__gm__ bfloat16_t*)q_cub, BH * M * CUB * D_DIM);
        kcGm.SetGlobalBuffer((__gm__ bfloat16_t*)k_cub, BH * M * CUB * D_DIM);
        vcGm.SetGlobalBuffer((__gm__ bfloat16_t*)v_cub, BH * M * CUB * D_DIM);
        qpGm.SetGlobalBuffer((__gm__ float*)q_pool, BH * M * D_DIM);
        kpGm.SetGlobalBuffer((__gm__ float*)k_pool, BH * M * D_DIM);
        outGm.SetGlobalBuffer((__gm__ bfloat16_t*)out, BH * N * D_DIM);
        this->BH = BH; this->T = T; this->Y = Y; this->X = X;
        this->NT = NT; this->NY = NY; this->NX = NX; this->M = M; this->K_eff = K_eff;

        // Total UB ~ 114 KB (comfortably inside 192 KB)
        pipe.InitBuffer(qBf16Buf, CUB * D_DIM * sizeof(bfloat16_t)); // 8 KB
        pipe.InitBuffer(qF32Buf,  CUB * D_DIM * sizeof(float));      // 16 KB
        pipe.InitBuffer(oF32Buf,  CUB * D_DIM * sizeof(float));      // 16 KB
        pipe.InitBuffer(kBf16Buf, CUB * D_DIM * sizeof(bfloat16_t)); // 8 KB
        pipe.InitBuffer(vBf16Buf, CUB * D_DIM * sizeof(bfloat16_t)); // 8 KB
        pipe.InitBuffer(kF32Buf,  CUB * D_DIM * sizeof(float));      // 16 KB
        pipe.InitBuffer(vF32Buf,  CUB * D_DIM * sizeof(float));      // 16 KB
        pipe.InitBuffer(prodBuf,  CUB * D_DIM * sizeof(float));      // 16 KB
        pipe.InitBuffer(foldBuf,  CUB * 64 * sizeof(float));         // 8 KB
        pipe.InitBuffer(qVecBuf,  D_DIM * sizeof(float));            // 512 B
        pipe.InitBuffer(sRowBuf,  CUB * sizeof(float));              // 128 B
        pipe.InitBuffer(pRowBuf,  CUB * sizeof(float));              // 128 B
        pipe.InitBuffer(tmp32Buf, CUB * sizeof(float));              // 128 B
    }

    __aicore__ inline void InsertTopK(float sc, int32_t id, float* topS, int32_t* topI, int32_t& cnt, int32_t K) {
        if (cnt < K) {
            int32_t pos = cnt++;
            topS[pos] = sc; topI[pos] = id;
            while (pos > 0) {
                bool better = (topS[pos] > topS[pos - 1]) ||
                              (topS[pos] == topS[pos - 1] && topI[pos] < topI[pos - 1]);
                if (!better) break;
                float ts = topS[pos - 1]; int32_t ti = topI[pos - 1];
                topS[pos - 1] = topS[pos]; topI[pos - 1] = topI[pos];
                topS[pos] = ts; topI[pos] = ti;
                --pos;
            }
        } else {
            bool better = (sc > topS[K - 1]) ||
                          (sc == topS[K - 1] && id < topI[K - 1]);
            if (better) {
                int32_t pos = K - 1;
                topS[pos] = sc; topI[pos] = id;
                while (pos > 0) {
                    bool b2 = (topS[pos] > topS[pos - 1]) ||
                              (topS[pos] == topS[pos - 1] && topI[pos] < topI[pos - 1]);
                    if (!b2) break;
                    float ts = topS[pos - 1]; int32_t ti = topI[pos - 1];
                    topS[pos - 1] = topS[pos]; topI[pos - 1] = topI[pos];
                    topS[pos] = ts; topI[pos] = ti;
                    --pos;
                }
            }
        }
    }

    __aicore__ inline void DotRows(
        LocalTensor<float>& qVec,
        LocalTensor<float>& kTile,
        int32_t curK,
        LocalTensor<float>& prod,
        LocalTensor<float>& fold,
        LocalTensor<float>& outDots) {
        for (int32_t j = 0; j < curK; ++j) {
            Mul(prod[j * D_DIM], kTile[j * D_DIM], qVec, D_DIM);
        }
        PipeBarrier<PIPE_V>();
        for (int32_t j = 0; j < curK; ++j) {
            Add(fold[j * 64], prod[j * D_DIM], prod[j * D_DIM + 64], 64);
        }
        PipeBarrier<PIPE_V>();
        WholeReduceSum<float>(outDots, fold, 64, curK, 1, 1, 8);
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void Process() {
        int64_t cid = GetBlockIdx();
        int64_t cnum = GetBlockNum();
        int64_t total = BH * M;

        LocalTensor<bfloat16_t> qBf16 = qBf16Buf.Get<bfloat16_t>();
        LocalTensor<float> qBlk = qF32Buf.Get<float>();
        LocalTensor<float> oBlk = oF32Buf.Get<float>();
        LocalTensor<bfloat16_t> kBf16 = kBf16Buf.Get<bfloat16_t>();
        LocalTensor<bfloat16_t> vBf16 = vBf16Buf.Get<bfloat16_t>();
        LocalTensor<float> kTile = kF32Buf.Get<float>();
        LocalTensor<float> vTile = vF32Buf.Get<float>();
        LocalTensor<float> prod = prodBuf.Get<float>();
        LocalTensor<float> fold = foldBuf.Get<float>();
        LocalTensor<float> qVec = qVecBuf.Get<float>();
        LocalTensor<float> sRow = sRowBuf.Get<float>();
        LocalTensor<float> pRow = pRowBuf.Get<float>();
        LocalTensor<float> tmp32 = tmp32Buf.Get<float>();

        float topS[MAX_TOPK];
        int32_t topI[MAX_TOPK];
        float rowMax[CUB];
        float rowSum[CUB];

        int32_t K = static_cast<int32_t>(K_eff);
        for (int64_t tid = cid; tid < total; tid += cnum) {
            int64_t bh = tid / M;
            int64_t c  = tid % M;

            // 1. Cuboid-level routing
            int32_t selCnt = 0;
            if (M <= K) {
                for (int32_t m = 0; m < static_cast<int32_t>(M); ++m) topI[selCnt++] = m;
            } else {
                DataCopy(qVec, qpGm[(bh * M + c) * D_DIM], D_DIM);
                PipeBarrier<PIPE_ALL>();
                for (int64_t base = 0; base < M; base += CUB) {
                    int32_t cur = static_cast<int32_t>(M - base);
                    if (cur > CUB) cur = CUB;
                    DataCopy(kTile, kpGm[(bh * M + base) * D_DIM], cur * D_DIM);
                    PipeBarrier<PIPE_ALL>();
                    DotRows(qVec, kTile, cur, prod, fold, sRow);
                    for (int32_t j = 0; j < cur; ++j) {
                        InsertTopK(sRow.GetValue(j), static_cast<int32_t>(base + j), topS, topI, selCnt, K);
                    }
                }
            }

            // 2. Load 32 query tokens of cuboid c & prescale by 1/sqrt(128)
            DataCopy(qBf16, qcGm[(bh * M + c) * CUB * D_DIM], CUB * D_DIM);
            PipeBarrier<PIPE_ALL>();
            Cast(qBlk, qBf16, RoundMode::CAST_NONE, CUB * D_DIM);
            PipeBarrier<PIPE_V>();
            Muls(qBlk, qBlk, INV_SQRT_128, CUB * D_DIM);
            Duplicate(oBlk, 0.0f, CUB * D_DIM);
            PipeBarrier<PIPE_V>();
            for (int32_t qi = 0; qi < CUB; ++qi) {
                rowMax[qi] = -1e30f;
                rowSum[qi] = 0.0f;
            }

            // 3. Online softmax attention over K_eff selected cuboids
            for (int32_t tk = 0; tk < selCnt; ++tk) {
                int64_t kid = topI[tk];
                DataCopy(kBf16, kcGm[(bh * M + kid) * CUB * D_DIM], CUB * D_DIM);
                DataCopy(vBf16, vcGm[(bh * M + kid) * CUB * D_DIM], CUB * D_DIM);
                PipeBarrier<PIPE_ALL>();
                Cast(kTile, kBf16, RoundMode::CAST_NONE, CUB * D_DIM);
                Cast(vTile, vBf16, RoundMode::CAST_NONE, CUB * D_DIM);
                PipeBarrier<PIPE_V>();

                for (int32_t qi = 0; qi < CUB; ++qi) {
                    LocalTensor<float> qRow = qBlk[qi * D_DIM];
                    DotRows(qRow, kTile, CUB, prod, fold, sRow);

                    float tMax = sRow.GetValue(0);
                    for (int32_t j = 1; j < CUB; ++j) {
                        float v = sRow.GetValue(j);
                        if (v > tMax) tMax = v;
                    }
                    float newMax = (rowMax[qi] > tMax) ? rowMax[qi] : tMax;
                    if (rowSum[qi] > 0.0f) {
                        Duplicate(tmp32, rowMax[qi] - newMax, 8);
                        PipeBarrier<PIPE_V>();
                        Exp(tmp32, tmp32, 8);
                        PipeBarrier<PIPE_ALL>();
                        float alpha = tmp32.GetValue(0);
                        Muls(oBlk[qi * D_DIM], oBlk[qi * D_DIM], alpha, D_DIM);
                        PipeBarrier<PIPE_V>();
                        rowSum[qi] *= alpha;
                    }
                    Adds(sRow, sRow, -newMax, CUB);
                    PipeBarrier<PIPE_V>();
                    Exp(pRow, sRow, CUB);
                    PipeBarrier<PIPE_ALL>();

                    float pSum = 0.0f;
                    for (int32_t j = 0; j < CUB; ++j) {
                        float p = pRow.GetValue(j);
                        pSum += p;
                        Axpy(oBlk[qi * D_DIM], vTile[j * D_DIM], p, D_DIM);
                        PipeBarrier<PIPE_V>();
                    }
                    rowMax[qi] = newMax;
                    rowSum[qi] += pSum;
                }
            }

            // 4. Normalize, cast to BF16, and scatter directly to 6D out[B, H, T, Y, X, 128]
            for (int32_t qi = 0; qi < CUB; ++qi) {
                float invL = 1.0f / rowSum[qi];
                Muls(oBlk[qi * D_DIM], oBlk[qi * D_DIM], invL, D_DIM);
            }
            PipeBarrier<PIPE_V>();
            Cast(qBf16, oBlk, RoundMode::CAST_RINT, CUB * D_DIM);
            PipeBarrier<PIPE_ALL>();

            int64_t tb = c / (NY * NX);
            int64_t rem = c % (NY * NX);
            int64_t yb = rem / NX;
            int64_t xb = rem % NX;
            int64_t bh_off = bh * T * Y * X;
            for (int64_t dt = 0; dt < CT; ++dt) {
                int64_t t = tb * CT + dt;
                for (int64_t dy = 0; dy < CY; ++dy) {
                    int64_t y = yb * CY + dy;
                    int64_t src_s = (dt * CY + dy) * CX;
                    int64_t dst_tok = bh_off + (t * Y + y) * X + xb * CX;
                    DataCopy(outGm[dst_tok * D_DIM], qBf16[src_s * D_DIM], CX * D_DIM);
                }
            }
            PipeBarrier<PIPE_ALL>();
        }
    }

private:
    TPipe pipe;
    TBuf<TPosition::VECCALC> qBf16Buf, qF32Buf, oF32Buf, kBf16Buf, vBf16Buf;
    TBuf<TPosition::VECCALC> kF32Buf, vF32Buf, prodBuf, foldBuf, qVecBuf, sRowBuf, pRowBuf, tmp32Buf;
    GlobalTensor<bfloat16_t> qcGm, kcGm, vcGm, outGm;
    GlobalTensor<float> qpGm, kpGm;
    int64_t BH, T, Y, X, NT, NY, NX, M, K_eff;
};

extern "C" __global__ __aicore__ void vsa_pack_pool_kernel(
    GM_ADDR q, GM_ADDR k, GM_ADDR v,
    GM_ADDR q_cub, GM_ADDR k_cub, GM_ADDR v_cub,
    GM_ADDR q_pool, GM_ADDR k_pool,
    int64_t BH, int64_t T, int64_t Y, int64_t X,
    int64_t NT, int64_t NY, int64_t NX) {
    VsaPackPoolOracle op;
    op.Init(q, k, v, q_cub, k_cub, v_cub, q_pool, k_pool, BH, T, Y, X, NT, NY, NX);
    op.Process();
}

extern "C" __global__ __aicore__ void vsa_route_attn_kernel(
    GM_ADDR q_cub, GM_ADDR k_cub, GM_ADDR v_cub,
    GM_ADDR q_pool, GM_ADDR k_pool, GM_ADDR out,
    int64_t BH, int64_t T, int64_t Y, int64_t X,
    int64_t NT, int64_t NY, int64_t NX, int64_t K_eff) {
    VsaRouteAttnOracle op;
    op.Init(q_cub, k_cub, v_cub, q_pool, k_pool, out, BH, T, Y, X, NT, NY, NX, K_eff);
    op.Process();
}

void launch_vsa_pack_pool(
    uint32_t blockDim, void* stream,
    void* q, void* k, void* v,
    void* q_cub, void* k_cub, void* v_cub,
    void* q_pool, void* k_pool,
    int64_t BH, int64_t T, int64_t Y, int64_t X,
    int64_t NT, int64_t NY, int64_t NX) {
    vsa_pack_pool_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(q), reinterpret_cast<uint8_t*>(k), reinterpret_cast<uint8_t*>(v),
        reinterpret_cast<uint8_t*>(q_cub), reinterpret_cast<uint8_t*>(k_cub), reinterpret_cast<uint8_t*>(v_cub),
        reinterpret_cast<uint8_t*>(q_pool), reinterpret_cast<uint8_t*>(k_pool),
        BH, T, Y, X, NT, NY, NX);
}

void launch_vsa_route_attn(
    uint32_t blockDim, void* stream,
    void* q_cub, void* k_cub, void* v_cub,
    void* q_pool, void* k_pool, void* out,
    int64_t BH, int64_t T, int64_t Y, int64_t X,
    int64_t NT, int64_t NY, int64_t NX, int64_t K_eff) {
    vsa_route_attn_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(q_cub), reinterpret_cast<uint8_t*>(k_cub), reinterpret_cast<uint8_t*>(v_cub),
        reinterpret_cast<uint8_t*>(q_pool), reinterpret_cast<uint8_t*>(k_pool), reinterpret_cast<uint8_t*>(out),
        BH, T, Y, X, NT, NY, NX, K_eff);
}
KERNEL_EOF

cat << 'SOL_EOF' > solution.py
import torch
import torch_npu
import c2a_ext

def forward(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, topk_cuboids: int = 8) -> torch.Tensor:
    return c2a_ext.vsa_3d_block_routing_forward(q, k, v, int(topk_cuboids))
SOL_EOF

bash build.sh
python3 dev_bench.py
