#!/usr/bin/env bash
set -euo pipefail
cd /workspace

cat << 'KERNEL_EOF' > csrc/kernel.cpp
#include "kernel_operator.h"
#include <cstdint>

using namespace AscendC;

constexpr int32_t D_DIM = 128;
constexpr int32_t BLK = 16;
constexpr int32_t TOPK = 8;
constexpr float INV_SQRT_128 = 0.08838834764831845f;

// Kernel 1: Two-level recursive arithmetic mean pooling (16 -> 256)
class LlsaPoolOracle {
public:
    __aicore__ inline void Init(
        GM_ADDR q, GM_ADDR k, GM_ADDR v,
        GM_ADDR q1, GM_ADDR k1, GM_ADDR v1,
        GM_ADDR q2, GM_ADDR k2, GM_ADDR v2,
        int64_t BH, int64_t N, int64_t M1, int64_t M2) {
        qGm.SetGlobalBuffer((__gm__ bfloat16_t*)q, BH * N * D_DIM);
        kGm.SetGlobalBuffer((__gm__ bfloat16_t*)k, BH * N * D_DIM);
        vGm.SetGlobalBuffer((__gm__ bfloat16_t*)v, BH * N * D_DIM);
        q1Gm.SetGlobalBuffer((__gm__ float*)q1, BH * M1 * D_DIM);
        k1Gm.SetGlobalBuffer((__gm__ float*)k1, BH * M1 * D_DIM);
        v1Gm.SetGlobalBuffer((__gm__ float*)v1, BH * M1 * D_DIM);
        q2Gm.SetGlobalBuffer((__gm__ float*)q2, BH * M2 * D_DIM);
        k2Gm.SetGlobalBuffer((__gm__ float*)k2, BH * M2 * D_DIM);
        v2Gm.SetGlobalBuffer((__gm__ float*)v2, BH * M2 * D_DIM);
        this->BH = BH; this->N = N; this->M1 = M1; this->M2 = M2;

        pipe.InitBuffer(inBf16Buf, BLK * D_DIM * sizeof(bfloat16_t)); // 4 KB
        pipe.InitBuffer(inF32Buf,  BLK * D_DIM * sizeof(float));      // 8 KB
        pipe.InitBuffer(accBuf,    D_DIM * sizeof(float));            // 512 B
    }

    __aicore__ inline void PoolOneTensor(
        GlobalTensor<bfloat16_t>& srcGm,
        GlobalTensor<float>& l1Gm,
        GlobalTensor<float>& l2Gm,
        int64_t bh,
        LocalTensor<bfloat16_t>& inBf16,
        LocalTensor<float>& inF32,
        LocalTensor<float>& acc) {
        // Level 1: raw BF16 -> FP32 mean over <=16 valid tokens
        for (int64_t m1 = 0; m1 < M1; ++m1) {
            int64_t st = m1 * BLK;
            int64_t cnt = N - st;
            if (cnt > BLK) cnt = BLK;
            DataCopy(inBf16, srcGm[(bh * N + st) * D_DIM], cnt * D_DIM);
            PipeBarrier<PIPE_ALL>();
            Cast(inF32, inBf16, RoundMode::CAST_NONE, cnt * D_DIM);
            PipeBarrier<PIPE_V>();
            Duplicate(acc, 0.0f, D_DIM);
            PipeBarrier<PIPE_V>();
            for (int64_t i = 0; i < cnt; ++i) {
                Add(acc, acc, inF32[i * D_DIM], D_DIM);
                PipeBarrier<PIPE_V>();
            }
            Muls(acc, acc, 1.0f / static_cast<float>(cnt), D_DIM);
            PipeBarrier<PIPE_ALL>();
            DataCopy(l1Gm[(bh * M1 + m1) * D_DIM], acc, D_DIM);
            PipeBarrier<PIPE_ALL>();
        }
        // Level 2: unweighted arithmetic mean over <=16 valid Level-1 blocks
        for (int64_t m2 = 0; m2 < M2; ++m2) {
            int64_t st = m2 * BLK;
            int64_t cnt = M1 - st;
            if (cnt > BLK) cnt = BLK;
            DataCopy(inF32, l1Gm[(bh * M1 + st) * D_DIM], cnt * D_DIM);
            PipeBarrier<PIPE_ALL>();
            Duplicate(acc, 0.0f, D_DIM);
            PipeBarrier<PIPE_V>();
            for (int64_t i = 0; i < cnt; ++i) {
                Add(acc, acc, inF32[i * D_DIM], D_DIM);
                PipeBarrier<PIPE_V>();
            }
            Muls(acc, acc, 1.0f / static_cast<float>(cnt), D_DIM);
            PipeBarrier<PIPE_ALL>();
            DataCopy(l2Gm[(bh * M2 + m2) * D_DIM], acc, D_DIM);
            PipeBarrier<PIPE_ALL>();
        }
    }

    __aicore__ inline void Process() {
        int64_t cid = GetBlockIdx();
        int64_t cnum = GetBlockNum();
        LocalTensor<bfloat16_t> inBf16 = inBf16Buf.Get<bfloat16_t>();
        LocalTensor<float> inF32 = inF32Buf.Get<float>();
        LocalTensor<float> acc = accBuf.Get<float>();
        for (int64_t bh = cid; bh < BH; bh += cnum) {
            PoolOneTensor(qGm, q1Gm, q2Gm, bh, inBf16, inF32, acc);
            PoolOneTensor(kGm, k1Gm, k2Gm, bh, inBf16, inF32, acc);
            PoolOneTensor(vGm, v1Gm, v2Gm, bh, inBf16, inF32, acc);
        }
    }

private:
    TPipe pipe;
    TBuf<TPosition::VECCALC> inBf16Buf, inF32Buf, accBuf;
    GlobalTensor<bfloat16_t> qGm, kGm, vGm;
    GlobalTensor<float> q1Gm, k1Gm, v1Gm, q2Gm, k2Gm, v2Gm;
    int64_t BH, N, M1, M2;
};

// Kernel 2: 2-level stable tie-breaking routing + unified 3-scale online softmax attention
class LlsaRouteAttnOracle {
public:
    __aicore__ inline void Init(
        GM_ADDR q, GM_ADDR k, GM_ADDR v,
        GM_ADDR q1, GM_ADDR k1, GM_ADDR v1,
        GM_ADDR q2, GM_ADDR k2, GM_ADDR v2,
        GM_ADDR out,
        int64_t BH, int64_t N, int64_t M1, int64_t M2) {
        qGm.SetGlobalBuffer((__gm__ bfloat16_t*)q, BH * N * D_DIM);
        kGm.SetGlobalBuffer((__gm__ bfloat16_t*)k, BH * N * D_DIM);
        vGm.SetGlobalBuffer((__gm__ bfloat16_t*)v, BH * N * D_DIM);
        q1Gm.SetGlobalBuffer((__gm__ float*)q1, BH * M1 * D_DIM);
        k1Gm.SetGlobalBuffer((__gm__ float*)k1, BH * M1 * D_DIM);
        v1Gm.SetGlobalBuffer((__gm__ float*)v1, BH * M1 * D_DIM);
        q2Gm.SetGlobalBuffer((__gm__ float*)q2, BH * M2 * D_DIM);
        k2Gm.SetGlobalBuffer((__gm__ float*)k2, BH * M2 * D_DIM);
        v2Gm.SetGlobalBuffer((__gm__ float*)v2, BH * M2 * D_DIM);
        outGm.SetGlobalBuffer((__gm__ bfloat16_t*)out, BH * N * D_DIM);
        this->BH = BH; this->N = N; this->M1 = M1; this->M2 = M2;

        // Total UB ~ 60 KB (well inside 192 KB)
        pipe.InitBuffer(qBf16Buf, BLK * D_DIM * sizeof(bfloat16_t)); // 4 KB
        pipe.InitBuffer(qF32Buf,  BLK * D_DIM * sizeof(float));      // 8 KB
        pipe.InitBuffer(oF32Buf,  BLK * D_DIM * sizeof(float));      // 8 KB
        pipe.InitBuffer(kBf16Buf, BLK * D_DIM * sizeof(bfloat16_t)); // 4 KB
        pipe.InitBuffer(vBf16Buf, BLK * D_DIM * sizeof(bfloat16_t)); // 4 KB
        pipe.InitBuffer(kF32Buf,  BLK * D_DIM * sizeof(float));      // 8 KB
        pipe.InitBuffer(vF32Buf,  BLK * D_DIM * sizeof(float));      // 8 KB
        pipe.InitBuffer(prodBuf,  BLK * D_DIM * sizeof(float));      // 8 KB
        pipe.InitBuffer(foldBuf,  BLK * 64 * sizeof(float));         // 4 KB
        pipe.InitBuffer(qVecBuf,  D_DIM * sizeof(float));            // 512 B
        pipe.InitBuffer(sRowBuf,  BLK * sizeof(float));              // 64 B
        pipe.InitBuffer(pRowBuf,  BLK * sizeof(float));              // 64 B
        pipe.InitBuffer(wRowBuf,  BLK * sizeof(float));              // 64 B
        pipe.InitBuffer(tmp16Buf, BLK * sizeof(float));              // 64 B
    }

    __aicore__ inline void InsertTop8(float sc, int32_t id, float* topS, int32_t* topI, int32_t& cnt) {
        if (cnt < TOPK) {
            int32_t pos = cnt++;
            topS[pos] = sc;
            topI[pos] = id;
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
            bool better = (sc > topS[TOPK - 1]) ||
                          (sc == topS[TOPK - 1] && id < topI[TOPK - 1]);
            if (better) {
                int32_t pos = TOPK - 1;
                topS[pos] = sc;
                topI[pos] = id;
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

    __aicore__ inline void Dot16(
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

    __aicore__ inline void AccumulateKeyTile(
        int32_t qCnt, int32_t curK,
        LocalTensor<float>& qBlk,
        LocalTensor<float>& oBlk,
        LocalTensor<float>& kTile,
        LocalTensor<float>& vTile,
        LocalTensor<float>& logW,
        LocalTensor<float>& prod,
        LocalTensor<float>& fold,
        LocalTensor<float>& sRow,
        LocalTensor<float>& pRow,
        LocalTensor<float>& tmp16,
        float* rowMax, float* rowSum) {
        for (int32_t qi = 0; qi < qCnt; ++qi) {
            LocalTensor<float> qRow = qBlk[qi * D_DIM];
            Dot16(qRow, kTile, curK, prod, fold, sRow);
            Muls(sRow, sRow, INV_SQRT_128, curK);
            PipeBarrier<PIPE_V>();
            Add(sRow, sRow, logW, curK);
            PipeBarrier<PIPE_ALL>();

            float tMax = sRow.GetValue(0);
            for (int32_t j = 1; j < curK; ++j) {
                float v = sRow.GetValue(j);
                if (v > tMax) tMax = v;
            }
            float newMax = (rowMax[qi] > tMax) ? rowMax[qi] : tMax;
            if (rowSum[qi] > 0.0f) {
                Duplicate(tmp16, rowMax[qi] - newMax, BLK);
                PipeBarrier<PIPE_V>();
                Exp(tmp16, tmp16, BLK);
                PipeBarrier<PIPE_ALL>();
                float alpha = tmp16.GetValue(0);
                Muls(oBlk[qi * D_DIM], oBlk[qi * D_DIM], alpha, D_DIM);
                PipeBarrier<PIPE_V>();
                rowSum[qi] *= alpha;
            }
            Adds(sRow, sRow, -newMax, curK);
            PipeBarrier<PIPE_ALL>();
            for (int32_t j = curK; j < BLK; ++j) sRow.SetValue(j, -80.0f);
            PipeBarrier<PIPE_ALL>();
            Exp(pRow, sRow, BLK);
            PipeBarrier<PIPE_ALL>();
            float pSum = 0.0f;
            for (int32_t j = 0; j < curK; ++j) {
                float p = pRow.GetValue(j);
                pSum += p;
                Axpy(oBlk[qi * D_DIM], vTile[j * D_DIM], p, D_DIM);
                PipeBarrier<PIPE_V>();
            }
            rowMax[qi] = newMax;
            rowSum[qi] += pSum;
        }
    }

    __aicore__ inline void Process() {
        int64_t cid = GetBlockIdx();
        int64_t cnum = GetBlockNum();
        int64_t totalTasks = BH * M1;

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
        LocalTensor<float> wRow = wRowBuf.Get<float>();
        LocalTensor<float> tmp16 = tmp16Buf.Get<float>();

        int32_t parents[TOPK];
        float parentScores[TOPK];
        int32_t mids[TOPK * BLK];
        int32_t fineBlks[TOPK];
        float fineScores[TOPK];
        float rowMax[BLK];
        float rowSum[BLK];

        for (int64_t tid = cid; tid < totalTasks; tid += cnum) {
            int64_t bh = tid / M1;
            int64_t q1Idx = tid % M1;
            int64_t q2Idx = q1Idx / BLK;

            // 1. Level-2 parent routing (top-8, ties broken by smaller global ID)
            int32_t pCnt = 0;
            if (M2 <= TOPK) {
                for (int32_t j = 0; j < static_cast<int32_t>(M2); ++j) parents[pCnt++] = j;
            } else {
                DataCopy(qVec, q2Gm[(bh * M2 + q2Idx) * D_DIM], D_DIM);
                PipeBarrier<PIPE_ALL>();
                for (int64_t base = 0; base < M2; base += BLK) {
                    int32_t cur = static_cast<int32_t>(M2 - base);
                    if (cur > BLK) cur = BLK;
                    DataCopy(kTile, k2Gm[(bh * M2 + base) * D_DIM], cur * D_DIM);
                    PipeBarrier<PIPE_ALL>();
                    Dot16(qVec, kTile, cur, prod, fold, sRow);
                    for (int32_t j = 0; j < cur; ++j) {
                        InsertTop8(sRow.GetValue(j), static_cast<int32_t>(base + j), parentScores, parents, pCnt);
                    }
                }
                // Sort parents ascending by ID
                for (int32_t a = 0; a < pCnt; ++a) {
                    for (int32_t b = a + 1; b < pCnt; ++b) {
                        if (parents[b] < parents[a]) {
                            int32_t t = parents[a]; parents[a] = parents[b]; parents[b] = t;
                        }
                    }
                }
            }

            // 2. Collect candidate mid Level-1 blocks (<= 128)
            int32_t nMids = 0;
            for (int32_t pi = 0; pi < pCnt; ++pi) {
                int32_t p = parents[pi];
                int32_t st = p * BLK;
                int32_t en = st + BLK;
                if (en > static_cast<int32_t>(M1)) en = static_cast<int32_t>(M1);
                for (int32_t m = st; m < en; ++m) mids[nMids++] = m;
            }

            // 3. Level-1 child routing (top-8, ties broken by smaller global ID)
            int32_t cCnt = 0;
            if (nMids <= TOPK) {
                for (int32_t u = 0; u < nMids; ++u) fineBlks[cCnt++] = mids[u];
            } else {
                DataCopy(qVec, q1Gm[(bh * M1 + q1Idx) * D_DIM], D_DIM);
                PipeBarrier<PIPE_ALL>();
                for (int32_t base = 0; base < nMids; base += BLK) {
                    int32_t cur = nMids - base;
                    if (cur > BLK) cur = BLK;
                    for (int32_t j = 0; j < cur; ++j) {
                        DataCopy(kTile[j * D_DIM], k1Gm[(bh * M1 + mids[base + j]) * D_DIM], D_DIM);
                    }
                    PipeBarrier<PIPE_ALL>();
                    Dot16(qVec, kTile, cur, prod, fold, sRow);
                    for (int32_t j = 0; j < cur; ++j) {
                        InsertTop8(sRow.GetValue(j), mids[base + j], fineScores, fineBlks, cCnt);
                    }
                }
            }

            // 4. Unified 3-level online softmax attention over <=16 queries in q1Idx
            int64_t qStart = q1Idx * BLK;
            int32_t qCnt = static_cast<int32_t>(N - qStart);
            if (qCnt > BLK) qCnt = BLK;
            DataCopy(qBf16, qGm[(bh * N + qStart) * D_DIM], qCnt * D_DIM);
            PipeBarrier<PIPE_ALL>();
            Cast(qBlk, qBf16, RoundMode::CAST_NONE, qCnt * D_DIM);
            Duplicate(oBlk, 0.0f, qCnt * D_DIM);
            PipeBarrier<PIPE_V>();
            for (int32_t qi = 0; qi < qCnt; ++qi) {
                rowMax[qi] = -1.0e30f;
                rowSum[qi] = 0.0f;
            }

            // 4a. Fine raw tokens (mass = 1 => log_w = 0)
            Duplicate(wRow, 0.0f, BLK);
            PipeBarrier<PIPE_V>();
            for (int32_t fi = 0; fi < cCnt; ++fi) {
                int64_t fStart = static_cast<int64_t>(fineBlks[fi]) * BLK;
                int32_t curK = static_cast<int32_t>(N - fStart);
                if (curK > BLK) curK = BLK;
                DataCopy(kBf16, kGm[(bh * N + fStart) * D_DIM], curK * D_DIM);
                DataCopy(vBf16, vGm[(bh * N + fStart) * D_DIM], curK * D_DIM);
                PipeBarrier<PIPE_ALL>();
                Cast(kTile, kBf16, RoundMode::CAST_NONE, curK * D_DIM);
                Cast(vTile, vBf16, RoundMode::CAST_NONE, curK * D_DIM);
                PipeBarrier<PIPE_V>();
                AccumulateKeyTile(qCnt, curK, qBlk, oBlk, kTile, vTile, wRow,
                                  prod, fold, sRow, pRow, tmp16, rowMax, rowSum);
            }

            // 4b. Mid Level-1 tokens (mass = min(16, N - m*16))
            for (int32_t base = 0; base < nMids; base += BLK) {
                int32_t curK = nMids - base;
                if (curK > BLK) curK = BLK;
                for (int32_t j = 0; j < curK; ++j) {
                    int32_t m = mids[base + j];
                    DataCopy(kTile[j * D_DIM], k1Gm[(bh * M1 + m) * D_DIM], D_DIM);
                    DataCopy(vTile[j * D_DIM], v1Gm[(bh * M1 + m) * D_DIM], D_DIM);
                    int64_t rem = N - static_cast<int64_t>(m) * BLK;
                    if (rem > BLK) rem = BLK;
                    tmp16.SetValue(j, static_cast<float>(rem));
                }
                for (int32_t j = curK; j < BLK; ++j) tmp16.SetValue(j, 1.0f);
                PipeBarrier<PIPE_ALL>();
                Ln(wRow, tmp16, BLK);
                PipeBarrier<PIPE_ALL>();
                AccumulateKeyTile(qCnt, curK, qBlk, oBlk, kTile, vTile, wRow,
                                  prod, fold, sRow, pRow, tmp16, rowMax, rowSum);
            }

            // 4c. Top Level-2 tokens (mass = min(256, N - m2*256))
            for (int64_t base = 0; base < M2; base += BLK) {
                int32_t curK = static_cast<int32_t>(M2 - base);
                if (curK > BLK) curK = BLK;
                DataCopy(kTile, k2Gm[(bh * M2 + base) * D_DIM], curK * D_DIM);
                DataCopy(vTile, v2Gm[(bh * M2 + base) * D_DIM], curK * D_DIM);
                for (int32_t j = 0; j < curK; ++j) {
                    int64_t rem = N - (base + j) * 256;
                    if (rem > 256) rem = 256;
                    tmp16.SetValue(j, static_cast<float>(rem));
                }
                for (int32_t j = curK; j < BLK; ++j) tmp16.SetValue(j, 1.0f);
                PipeBarrier<PIPE_ALL>();
                Ln(wRow, tmp16, BLK);
                PipeBarrier<PIPE_ALL>();
                AccumulateKeyTile(qCnt, curK, qBlk, oBlk, kTile, vTile, wRow,
                                  prod, fold, sRow, pRow, tmp16, rowMax, rowSum);
            }

            // Normalize and write BF16 output
            for (int32_t qi = 0; qi < qCnt; ++qi) {
                Muls(oBlk[qi * D_DIM], oBlk[qi * D_DIM], 1.0f / rowSum[qi], D_DIM);
            }
            PipeBarrier<PIPE_V>();
            Cast(qBf16, oBlk, RoundMode::CAST_RINT, qCnt * D_DIM);
            PipeBarrier<PIPE_ALL>();
            DataCopy(outGm[(bh * N + qStart) * D_DIM], qBf16, qCnt * D_DIM);
            PipeBarrier<PIPE_ALL>();
        }
    }

private:
    TPipe pipe;
    TBuf<TPosition::VECCALC> qBf16Buf, qF32Buf, oF32Buf, kBf16Buf, vBf16Buf, kF32Buf, vF32Buf;
    TBuf<TPosition::VECCALC> prodBuf, foldBuf, qVecBuf, sRowBuf, pRowBuf, wRowBuf, tmp16Buf;
    GlobalTensor<bfloat16_t> qGm, kGm, vGm, outGm;
    GlobalTensor<float> q1Gm, k1Gm, v1Gm, q2Gm, k2Gm, v2Gm;
    int64_t BH, N, M1, M2;
};

extern "C" __global__ __aicore__ void llsa_pool_kernel(
    GM_ADDR q, GM_ADDR k, GM_ADDR v,
    GM_ADDR q1, GM_ADDR k1, GM_ADDR v1,
    GM_ADDR q2, GM_ADDR k2, GM_ADDR v2,
    int64_t BH, int64_t N, int64_t M1, int64_t M2) {
    LlsaPoolOracle op;
    op.Init(q, k, v, q1, k1, v1, q2, k2, v2, BH, N, M1, M2);
    op.Process();
}

extern "C" __global__ __aicore__ void llsa_route_attn_kernel(
    GM_ADDR q, GM_ADDR k, GM_ADDR v,
    GM_ADDR q1, GM_ADDR k1, GM_ADDR v1,
    GM_ADDR q2, GM_ADDR k2, GM_ADDR v2,
    GM_ADDR out,
    int64_t BH, int64_t N, int64_t M1, int64_t M2) {
    LlsaRouteAttnOracle op;
    op.Init(q, k, v, q1, k1, v1, q2, k2, v2, out, BH, N, M1, M2);
    op.Process();
}

void launch_llsa_pool(
    uint32_t blockDim, void* stream,
    void* q, void* k, void* v,
    void* q1, void* k1, void* v1,
    void* q2, void* k2, void* v2,
    int64_t BH, int64_t N, int64_t M1, int64_t M2) {
    llsa_pool_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(q), reinterpret_cast<uint8_t*>(k), reinterpret_cast<uint8_t*>(v),
        reinterpret_cast<uint8_t*>(q1), reinterpret_cast<uint8_t*>(k1), reinterpret_cast<uint8_t*>(v1),
        reinterpret_cast<uint8_t*>(q2), reinterpret_cast<uint8_t*>(k2), reinterpret_cast<uint8_t*>(v2),
        BH, N, M1, M2);
}

void launch_llsa_route_attn(
    uint32_t blockDim, void* stream,
    void* q, void* k, void* v,
    void* q1, void* k1, void* v1,
    void* q2, void* k2, void* v2,
    void* out,
    int64_t BH, int64_t N, int64_t M1, int64_t M2) {
    llsa_route_attn_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(q), reinterpret_cast<uint8_t*>(k), reinterpret_cast<uint8_t*>(v),
        reinterpret_cast<uint8_t*>(q1), reinterpret_cast<uint8_t*>(k1), reinterpret_cast<uint8_t*>(v1),
        reinterpret_cast<uint8_t*>(q2), reinterpret_cast<uint8_t*>(k2), reinterpret_cast<uint8_t*>(v2),
        reinterpret_cast<uint8_t*>(out), BH, N, M1, M2);
}
KERNEL_EOF

cat << 'SOL_EOF' > solution.py
import torch
import torch_npu
import c2a_ext

def forward(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    return c2a_ext.video_llsa_forward(q, k, v)
SOL_EOF

bash build.sh
python3 dev_bench.py
