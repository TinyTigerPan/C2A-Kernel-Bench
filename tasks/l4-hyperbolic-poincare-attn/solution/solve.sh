#!/usr/bin/env bash
set -euo pipefail
cd /workspace

cat << 'KERNEL_EOF' > csrc/kernel.cpp
#include "kernel_operator.h"
#include <cstdint>

using namespace AscendC;

constexpr int32_t MAX_D = 64;
constexpr int32_t KV_TILE = 64;
constexpr int32_t BQ = 32;
constexpr int32_t BK = 128;

// Helper: accurate Rsqrt with 1 Newton-Raphson step on UB tensor (dst != src != tmp1 != tmp2)
__aicore__ inline void AccurateRsqrt(
    LocalTensor<float>& dst, LocalTensor<float>& src,
    LocalTensor<float>& tmp1, LocalTensor<float>& tmp2, int32_t count) {
    Rsqrt(dst, src, count);
    PipeBarrier<PIPE_V>();
    Mul(tmp1, dst, dst, count);
    PipeBarrier<PIPE_V>();
    Mul(tmp2, src, tmp1, count);
    PipeBarrier<PIPE_V>();
    Muls(tmp2, tmp2, -0.5f, count);
    PipeBarrier<PIPE_V>();
    Adds(tmp2, tmp2, 1.5f, count);
    PipeBarrier<PIPE_V>();
    Mul(dst, dst, tmp2, count);
    PipeBarrier<PIPE_V>();
}

// Kernel 1: Precompute ||k_j||^2, Klein gamma_j, gamma_j * v_K_j, AND transposed k_T[BH, D, N] once!
class PoincarePrecomputeKvOracle {
public:
    __aicore__ inline void Init(
        GM_ADDR k, GM_ADDR v, GM_ADDR nk_buf, GM_ADDR gamma_buf, GM_ADDR vkg_buf, GM_ADDR kt_buf,
        int64_t BH, int64_t N, int64_t D, float c) {
        kGm.SetGlobalBuffer((__gm__ float*)k, BH * N * D);
        vGm.SetGlobalBuffer((__gm__ float*)v, BH * N * D);
        nkGm.SetGlobalBuffer((__gm__ float*)nk_buf, BH * N);
        gamGm.SetGlobalBuffer((__gm__ float*)gamma_buf, BH * N);
        vkgGm.SetGlobalBuffer((__gm__ float*)vkg_buf, BH * N * D);
        ktGm.SetGlobalBuffer((__gm__ float*)kt_buf, BH * D * N);
        this->BH = BH; this->N = N; this->D = D; this->c = c;

        pipe.InitBuffer(kBuf,   KV_TILE * MAX_D * sizeof(float)); // 16 KB
        pipe.InitBuffer(vBuf,   KV_TILE * MAX_D * sizeof(float)); // 16 KB
        pipe.InitBuffer(ktBuf,  MAX_D * KV_TILE * sizeof(float)); // 16 KB
        pipe.InitBuffer(sqBuf,  KV_TILE * MAX_D * sizeof(float)); // 16 KB
        pipe.InitBuffer(nkBuf,  KV_TILE * sizeof(float));         // 256 B
        pipe.InitBuffer(nvBuf,  KV_TILE * sizeof(float));         // 256 B
        pipe.InitBuffer(ksBuf,  KV_TILE * sizeof(float));         // 256 B
        pipe.InitBuffer(gamBuf, KV_TILE * sizeof(float));         // 256 B
        pipe.InitBuffer(t1Buf,  KV_TILE * sizeof(float));         // 256 B
        pipe.InitBuffer(t2Buf,  KV_TILE * sizeof(float));         // 256 B
        pipe.InitBuffer(t3Buf,  KV_TILE * sizeof(float));         // 256 B
    }

    __aicore__ inline void Process() {
        int64_t cid = GetBlockIdx();
        int64_t cnum = GetBlockNum();
        int64_t tilesPerBH = (N + KV_TILE - 1) / KV_TILE;
        int64_t total = BH * tilesPerBH;

        LocalTensor<float> kLoc = kBuf.Get<float>();
        LocalTensor<float> vLoc = vBuf.Get<float>();
        LocalTensor<float> ktLoc = ktBuf.Get<float>();
        LocalTensor<float> sqLoc = sqBuf.Get<float>();
        LocalTensor<float> nkLoc = nkBuf.Get<float>();
        LocalTensor<float> nvLoc = nvBuf.Get<float>();
        LocalTensor<float> ksLoc = ksBuf.Get<float>();
        LocalTensor<float> gamLoc = gamBuf.Get<float>();
        LocalTensor<float> t1Loc = t1Buf.Get<float>();
        LocalTensor<float> t2Loc = t2Buf.Get<float>();
        LocalTensor<float> t3Loc = t3Buf.Get<float>();

        int32_t dVal = static_cast<int32_t>(D);
        int32_t repStride = dVal / 8;

        for (int64_t tid = cid; tid < total; tid += cnum) {
            int64_t bh = tid / tilesPerBH;
            int64_t j0 = (tid % tilesPerBH) * KV_TILE;
            int32_t cnt = static_cast<int32_t>(N - j0);
            if (cnt > KV_TILE) cnt = KV_TILE;

            int64_t off = (bh * N + j0) * D;
            DataCopy(kLoc, kGm[off], cnt * dVal);
            DataCopy(vLoc, vGm[off], cnt * dVal);
            PipeBarrier<PIPE_ALL>();

            // Transpose kLoc[cnt, D] -> ktLoc[D, KV_TILE] ONCE
            for (int32_t d = 0; d < dVal; ++d) {
                for (int32_t j = 0; j < cnt; ++j) {
                    ktLoc.SetValue(d * KV_TILE + j, kLoc.GetValue(j * dVal + d));
                }
            }
            PipeBarrier<PIPE_ALL>();
            DataCopyExtParams copyParams{1, static_cast<uint32_t>(cnt * sizeof(float)), 0, 0, 0};
            for (int32_t d = 0; d < dVal; ++d) {
                DataCopyPad(ktGm[(bh * D + d) * N + j0], ktLoc[d * KV_TILE], copyParams);
            }

            Duplicate(nkLoc, 0.0f, KV_TILE);
            Duplicate(nvLoc, 0.0f, KV_TILE);
            PipeBarrier<PIPE_V>();
            Mul(sqLoc, kLoc, kLoc, cnt * dVal);
            PipeBarrier<PIPE_V>();
            WholeReduceSum<float>(nkLoc, sqLoc, dVal, cnt, 1, 1, repStride);

            Mul(sqLoc, vLoc, vLoc, cnt * dVal);
            PipeBarrier<PIPE_V>();
            WholeReduceSum<float>(nvLoc, sqLoc, dVal, cnt, 1, 1, repStride);
            PipeBarrier<PIPE_V>();

            // k_scale = 2 / (1 + c * nv) — DISTINCT dst/src0/src1 for Div!
            Muls(t1Loc, nvLoc, c, KV_TILE);
            PipeBarrier<PIPE_V>();
            Adds(t1Loc, t1Loc, 1.0f, KV_TILE);
            PipeBarrier<PIPE_V>();
            Duplicate(t2Loc, 2.0f, KV_TILE);
            PipeBarrier<PIPE_V>();
            Div(ksLoc, t2Loc, t1Loc, KV_TILE);
            PipeBarrier<PIPE_V>();

            // gamma = rsqrt(max(1 - c * nv * k_scale^2, 1e-6))
            Mul(t1Loc, ksLoc, ksLoc, KV_TILE);
            PipeBarrier<PIPE_V>();
            Mul(t1Loc, t1Loc, nvLoc, KV_TILE);
            PipeBarrier<PIPE_V>();
            Muls(t1Loc, t1Loc, -c, KV_TILE);
            PipeBarrier<PIPE_V>();
            Adds(t1Loc, t1Loc, 1.0f, KV_TILE);
            PipeBarrier<PIPE_V>();
            Maxs(t1Loc, t1Loc, 1e-6f, KV_TILE);
            PipeBarrier<PIPE_V>();
            AccurateRsqrt(gamLoc, t1Loc, t2Loc, t3Loc, KV_TILE);

            Mul(t1Loc, ksLoc, gamLoc, KV_TILE);
            PipeBarrier<PIPE_ALL>();

            for (int32_t j = 0; j < cnt; ++j) {
                float vm = t1Loc.GetValue(j);
                Muls(vLoc[j * dVal], vLoc[j * dVal], vm, dVal);
            }
            PipeBarrier<PIPE_ALL>();

            DataCopy(vkgGm[off], vLoc, cnt * dVal);
            DataCopyPad(nkGm[bh * N + j0], nkLoc, copyParams);
            DataCopyPad(gamGm[bh * N + j0], gamLoc, copyParams);
            PipeBarrier<PIPE_ALL>();
        }
    }

private:
    TPipe pipe;
    TBuf<TPosition::VECCALC> kBuf, vBuf, ktBuf, sqBuf, nkBuf, nvBuf, ksBuf, gamBuf, t1Buf, t2Buf, t3Buf;
    GlobalTensor<float> kGm, vGm, nkGm, gamGm, vkgGm, ktGm;
    int64_t BH, N, D;
    float c;
};

// Kernel 2: High-throughput 4-query batched 128-wide SIMD Poincare attention (ZERO transpose in inner loop!)
class PoincareAttnOracle {
public:
    __aicore__ inline void Init(
        GM_ADDR q, GM_ADDR kt_buf, GM_ADDR nk_buf, GM_ADDR gamma_buf, GM_ADDR vkg_buf, GM_ADDR out,
        int64_t BH, int64_t N, int64_t D, float beta, float c) {
        qGm.SetGlobalBuffer((__gm__ float*)q, BH * N * D);
        ktGm.SetGlobalBuffer((__gm__ float*)kt_buf, BH * D * N);
        nkGm.SetGlobalBuffer((__gm__ float*)nk_buf, BH * N);
        gamGm.SetGlobalBuffer((__gm__ float*)gamma_buf, BH * N);
        vkgGm.SetGlobalBuffer((__gm__ float*)vkg_buf, BH * N * D);
        outGm.SetGlobalBuffer((__gm__ float*)out, BH * N * D);
        this->BH = BH; this->N = N; this->D = D; this->beta = beta; this->c = c;

        // Total UB ~ 104 KB (well inside 192 KB)
        pipe.InitBuffer(qBuf,      BQ * MAX_D * sizeof(float)); // 8 KB
        pipe.InitBuffer(numBuf,    BQ * MAX_D * sizeof(float)); // 8 KB
        pipe.InitBuffer(qSqBuf,    BQ * MAX_D * sizeof(float)); // 8 KB
        pipe.InitBuffer(kTBuf,     MAX_D * BK * sizeof(float)); // 32 KB
        pipe.InitBuffer(vkgBuf,    BK * MAX_D * sizeof(float)); // 32 KB
        pipe.InitBuffer(nqBuf,     BQ * sizeof(float));         // 128 B
        pipe.InitBuffer(nkBuf,     BK * sizeof(float));         // 512 B
        pipe.InitBuffer(omcnkBuf,  BK * sizeof(float));         // 512 B
        pipe.InitBuffer(gamBuf,    BK * sizeof(float));         // 512 B
        pipe.InitBuffer(dot4Buf,   4 * BK * sizeof(float));     // 2 KB
        pipe.InitBuffer(p4Buf,     4 * BK * sizeof(float));     // 2 KB
        pipe.InitBuffer(argBuf,    BK * sizeof(float));         // 512 B
        pipe.InitBuffer(denBuf,    BK * sizeof(float));         // 512 B
        pipe.InitBuffer(divBuf,    BK * sizeof(float));         // 512 B
        pipe.InitBuffer(tmpBuf,    BK * sizeof(float));         // 512 B
        pipe.InitBuffer(tmp2Buf,   BK * sizeof(float));         // 512 B
        pipe.InitBuffer(workBuf,   BK * sizeof(float));         // 512 B
    }

    __aicore__ inline void Process() {
        int64_t cid = GetBlockIdx();
        int64_t cnum = GetBlockNum();
        int64_t qTilesPerBH = (N + BQ - 1) / BQ;
        int64_t total = BH * qTilesPerBH;

        LocalTensor<float> qBlk = qBuf.Get<float>();
        LocalTensor<float> numBlk = numBuf.Get<float>();
        LocalTensor<float> qSq = qSqBuf.Get<float>();
        LocalTensor<float> kT = kTBuf.Get<float>();
        LocalTensor<float> vkgTile = vkgBuf.Get<float>();
        LocalTensor<float> nqVec = nqBuf.Get<float>();
        LocalTensor<float> nkVec = nkBuf.Get<float>();
        LocalTensor<float> omcnk = omcnkBuf.Get<float>();
        LocalTensor<float> gamVec = gamBuf.Get<float>();
        LocalTensor<float> dot4 = dot4Buf.Get<float>();
        LocalTensor<float> p4 = p4Buf.Get<float>();
        LocalTensor<float> argVec = argBuf.Get<float>();
        LocalTensor<float> denVec = denBuf.Get<float>();
        LocalTensor<float> divVec = divBuf.Get<float>();
        LocalTensor<float> tmpVec = tmpBuf.Get<float>();
        LocalTensor<float> tmp2Vec = tmp2Buf.Get<float>();
        LocalTensor<float> workVec = workBuf.Get<float>();

        int32_t dVal = static_cast<int32_t>(D);
        int32_t repStride = dVal / 8;

        Duplicate(tmpVec, c, 8);
        PipeBarrier<PIPE_V>();
        AccurateRsqrt(tmp2Vec, tmpVec, argVec, denVec, 8);
        PipeBarrier<PIPE_ALL>();
        float invSqrtC = tmp2Vec.GetValue(0);
        float negBetaInvSqrtC = -beta * invSqrtC;

        float rowMax[BQ];
        float rowDen[BQ];
        float nqArr[BQ];
        float omcnqArr[BQ];
        DataCopyPadExtParams<float> noPad{false, 0, 0, 0.0f};

        for (int64_t tid = cid; tid < total; tid += cnum) {
            int64_t bh = tid / qTilesPerBH;
            int64_t i0 = (tid % qTilesPerBH) * BQ;
            int32_t qCnt = static_cast<int32_t>(N - i0);
            if (qCnt > BQ) qCnt = BQ;

            int64_t qOff = (bh * N + i0) * D;
            DataCopy(qBlk, qGm[qOff], qCnt * dVal);
            PipeBarrier<PIPE_ALL>();

            Mul(qSq, qBlk, qBlk, qCnt * dVal);
            PipeBarrier<PIPE_V>();
            WholeReduceSum<float>(nqVec, qSq, dVal, qCnt, 1, 1, repStride);
            Duplicate(numBlk, 0.0f, qCnt * dVal);
            PipeBarrier<PIPE_ALL>();

            for (int32_t qi = 0; qi < qCnt; ++qi) {
                float nq = nqVec.GetValue(qi);
                nqArr[qi] = nq;
                omcnqArr[qi] = 1.0f - c * nq;
                rowMax[qi] = -1e30f;
                rowDen[qi] = 0.0f;
            }

            for (int64_t j0 = 0; j0 < N; j0 += BK) {
                int32_t kCnt = static_cast<int32_t>(N - j0);
                if (kCnt > BK) kCnt = BK;

                Duplicate(nkVec, 0.0f, BK);
                Duplicate(gamVec, 0.0f, BK);
                if (kCnt < BK) {
                    Duplicate(kT, 0.0f, dVal * BK);
                }
                PipeBarrier<PIPE_ALL>();

                DataCopy(vkgTile, vkgGm[(bh * N + j0) * D], kCnt * dVal);
                DataCopyExtParams padParams{1, static_cast<uint32_t>(kCnt * sizeof(float)), 0, 0, 0};
                DataCopyPad(nkVec, nkGm[bh * N + j0], padParams, noPad);
                DataCopyPad(gamVec, gamGm[bh * N + j0], padParams, noPad);
                for (int32_t d = 0; d < dVal; ++d) {
                    DataCopyPad(kT[d * BK], ktGm[(bh * D + d) * N + j0], padParams, noPad);
                }
                PipeBarrier<PIPE_ALL>();

                // Precompute 1 - c * nk[j]
                Muls(omcnk, nkVec, -c, BK);
                PipeBarrier<PIPE_V>();
                Adds(omcnk, omcnk, 1.0f, BK);
                PipeBarrier<PIPE_V>();

                // Batch 4 queries at a time to saturate the vector pipeline with zero stalls!
                for (int32_t qi0 = 0; qi0 < qCnt; qi0 += 4) {
                    int32_t bqCur = qCnt - qi0;
                    if (bqCur > 4) bqCur = 4;

                    Duplicate(dot4, 0.0f, bqCur * BK);
                    PipeBarrier<PIPE_V>();
                    if (bqCur == 4) {
                        for (int32_t d = 0; d < dVal; ++d) {
                            float q0 = qBlk.GetValue((qi0 + 0) * dVal + d);
                            float q1 = qBlk.GetValue((qi0 + 1) * dVal + d);
                            float q2 = qBlk.GetValue((qi0 + 2) * dVal + d);
                            float q3 = qBlk.GetValue((qi0 + 3) * dVal + d);
                            Axpy(dot4[0 * BK], kT[d * BK], q0, BK);
                            Axpy(dot4[1 * BK], kT[d * BK], q1, BK);
                            Axpy(dot4[2 * BK], kT[d * BK], q2, BK);
                            Axpy(dot4[3 * BK], kT[d * BK], q3, BK);
                            PipeBarrier<PIPE_V>();
                        }
                    } else {
                        for (int32_t d = 0; d < dVal; ++d) {
                            for (int32_t r = 0; r < bqCur; ++r) {
                                float qv = qBlk.GetValue((qi0 + r) * dVal + d);
                                Axpy(dot4[r * BK], kT[d * BK], qv, BK);
                            }
                            PipeBarrier<PIPE_V>();
                        }
                    }

                    // Poincare distance + online softmax per query in micro-batch
                    for (int32_t r = 0; r < bqCur; ++r) {
                        int32_t qi = qi0 + r;
                        LocalTensor<float> dRow = dot4[r * BK];
                        LocalTensor<float> pRow = p4[r * BK];

                        // sqdist = max(nq_i + nk_j - 2 * dot, 0)
                        Muls(argVec, dRow, -2.0f, BK);
                        PipeBarrier<PIPE_V>();
                        Add(argVec, argVec, nkVec, BK);
                        PipeBarrier<PIPE_V>();
                        Adds(argVec, argVec, nqArr[qi], BK);
                        PipeBarrier<PIPE_V>();
                        Maxs(argVec, argVec, 0.0f, BK);
                        PipeBarrier<PIPE_V>();

                        // denom = max((1 - c*nq_i)*(1 - c*nk_j), 1e-6)
                        Muls(denVec, omcnk, omcnqArr[qi], BK);
                        PipeBarrier<PIPE_V>();
                        Maxs(denVec, denVec, 1e-6f, BK);
                        PipeBarrier<PIPE_V>();

                        // u = max(1 + 2*c*sqdist / denom, 1 + 1e-6) — DISTINCT dst/src0/src1 for Div!
                        Muls(argVec, argVec, 2.0f * c, BK);
                        PipeBarrier<PIPE_V>();
                        Div(divVec, argVec, denVec, BK);
                        PipeBarrier<PIPE_V>();
                        Adds(argVec, divVec, 1.0f, BK);
                        PipeBarrier<PIPE_V>();
                        Maxs(argVec, argVec, 1.0f + 1e-6f, BK);
                        PipeBarrier<PIPE_V>();

                        // arcosh(u) = ln(u + sqrt(u^2 - 1)), logit = -beta/sqrt(c) * arcosh(u)
                        Mul(tmpVec, argVec, argVec, BK);
                        PipeBarrier<PIPE_V>();
                        Adds(tmpVec, tmpVec, -1.0f, BK);
                        PipeBarrier<PIPE_V>();
                        Sqrt(tmpVec, tmpVec, BK);
                        PipeBarrier<PIPE_V>();
                        Add(tmpVec, tmpVec, argVec, BK);
                        PipeBarrier<PIPE_V>();
                        Ln(tmpVec, tmpVec, BK);
                        PipeBarrier<PIPE_V>();
                        Muls(tmpVec, tmpVec, negBetaInvSqrtC, BK);
                        PipeBarrier<PIPE_ALL>();

                        if (kCnt < BK) {
                            for (int32_t jj = kCnt; jj < BK; ++jj) tmpVec.SetValue(jj, -1e30f);
                            PipeBarrier<PIPE_ALL>();
                        }
                        ReduceMax<float>(tmp2Vec, tmpVec, workVec, BK, false);
                        PipeBarrier<PIPE_ALL>();
                        float tMax = tmp2Vec.GetValue(0);

                        float newMax = (rowMax[qi] > tMax) ? rowMax[qi] : tMax;
                        if (rowDen[qi] > 0.0f) {
                            Duplicate(tmp2Vec, rowMax[qi] - newMax, 8);
                            PipeBarrier<PIPE_V>();
                            Exp(tmp2Vec, tmp2Vec, 8);
                            PipeBarrier<PIPE_ALL>();
                            float alpha = tmp2Vec.GetValue(0);
                            Muls(numBlk[qi * dVal], numBlk[qi * dVal], alpha, dVal);
                            PipeBarrier<PIPE_V>();
                            rowDen[qi] *= alpha;
                        }
                        Adds(tmpVec, tmpVec, -newMax, BK);
                        PipeBarrier<PIPE_V>();
                        Maxs(tmpVec, tmpVec, -88.0f, BK);
                        PipeBarrier<PIPE_V>();
                        Exp(pRow, tmpVec, BK);
                        PipeBarrier<PIPE_V>();
                        Mul(tmpVec, pRow, gamVec, BK);
                        PipeBarrier<PIPE_V>();
                        ReduceSum<float>(tmp2Vec, tmpVec, workVec, BK);
                        PipeBarrier<PIPE_ALL>();

                        rowDen[qi] += tmp2Vec.GetValue(0);
                        rowMax[qi] = newMax;
                    }

                    // Accumulate numBlk for all bqCur queries simultaneously!
                    if (bqCur == 4) {
                        for (int32_t jj = 0; jj < kCnt; ++jj) {
                            float w0 = p4.GetValue(0 * BK + jj);
                            float w1 = p4.GetValue(1 * BK + jj);
                            float w2 = p4.GetValue(2 * BK + jj);
                            float w3 = p4.GetValue(3 * BK + jj);
                            Axpy(numBlk[(qi0 + 0) * dVal], vkgTile[jj * dVal], w0, dVal);
                            Axpy(numBlk[(qi0 + 1) * dVal], vkgTile[jj * dVal], w1, dVal);
                            Axpy(numBlk[(qi0 + 2) * dVal], vkgTile[jj * dVal], w2, dVal);
                            Axpy(numBlk[(qi0 + 3) * dVal], vkgTile[jj * dVal], w3, dVal);
                            PipeBarrier<PIPE_V>();
                        }
                    } else {
                        for (int32_t jj = 0; jj < kCnt; ++jj) {
                            for (int32_t r = 0; r < bqCur; ++r) {
                                float wv = p4.GetValue(r * BK + jj);
                                Axpy(numBlk[(qi0 + r) * dVal], vkgTile[jj * dVal], wv, dVal);
                            }
                            PipeBarrier<PIPE_V>();
                        }
                    }
                }
            }

            // Klein midpoint -> Poincare ball projection (DISTINCT dst/src0/src1 for Div!)
            for (int32_t qi = 0; qi < qCnt; ++qi) {
                float invD = 1.0f / rowDen[qi];
                Muls(numBlk[qi * dVal], numBlk[qi * dVal], invD, dVal);
            }
            PipeBarrier<PIPE_V>();
            Mul(qSq, numBlk, numBlk, qCnt * dVal);
            PipeBarrier<PIPE_V>();
            WholeReduceSum<float>(nqVec, qSq, dVal, qCnt, 1, 1, repStride);
            PipeBarrier<PIPE_V>();
            Muls(tmpVec, nqVec, -c, BQ);
            PipeBarrier<PIPE_V>();
            Adds(tmpVec, tmpVec, 1.0f, BQ);
            PipeBarrier<PIPE_V>();
            Maxs(tmpVec, tmpVec, 1e-6f, BQ);
            PipeBarrier<PIPE_V>();
            Sqrt(tmpVec, tmpVec, BQ);
            PipeBarrier<PIPE_V>();
            Adds(tmpVec, tmpVec, 1.0f, BQ);
            PipeBarrier<PIPE_V>();
            Duplicate(tmp2Vec, 1.0f, BQ);
            PipeBarrier<PIPE_V>();
            Div(divVec, tmp2Vec, tmpVec, BQ);
            PipeBarrier<PIPE_ALL>();

            for (int32_t qi = 0; qi < qCnt; ++qi) {
                float ps = divVec.GetValue(qi);
                Muls(numBlk[qi * dVal], numBlk[qi * dVal], ps, dVal);
            }
            PipeBarrier<PIPE_ALL>();
            DataCopy(outGm[qOff], numBlk, qCnt * dVal);
            PipeBarrier<PIPE_ALL>();
        }
    }

private:
    TPipe pipe;
    TBuf<TPosition::VECCALC> qBuf, numBuf, qSqBuf, kTBuf, vkgBuf;
    TBuf<TPosition::VECCALC> nqBuf, nkBuf, omcnkBuf, gamBuf, dot4Buf, p4Buf;
    TBuf<TPosition::VECCALC> argBuf, denBuf, divBuf, tmpBuf, tmp2Buf, workBuf;
    GlobalTensor<float> qGm, ktGm, nkGm, gamGm, vkgGm, outGm;
    int64_t BH, N, D;
    float beta, c;
};

extern "C" __global__ __aicore__ void poincare_precompute_kv_kernel(
    GM_ADDR k, GM_ADDR v, GM_ADDR nk_buf, GM_ADDR gamma_buf, GM_ADDR vkg_buf, GM_ADDR kt_buf,
    int64_t BH, int64_t N, int64_t D, float c) {
    PoincarePrecomputeKvOracle op;
    op.Init(k, v, nk_buf, gamma_buf, vkg_buf, kt_buf, BH, N, D, c);
    op.Process();
}

extern "C" __global__ __aicore__ void poincare_attn_kernel(
    GM_ADDR q, GM_ADDR kt_buf, GM_ADDR nk_buf, GM_ADDR gamma_buf, GM_ADDR vkg_buf, GM_ADDR out,
    int64_t BH, int64_t N, int64_t D, float beta, float c) {
    PoincareAttnOracle op;
    op.Init(q, kt_buf, nk_buf, gamma_buf, vkg_buf, out, BH, N, D, beta, c);
    op.Process();
}

void launch_poincare_precompute_kv(
    uint32_t blockDim, void* stream,
    void* k, void* v,
    void* nk_buf, void* gamma_buf, void* vkg_buf, void* kt_buf,
    int64_t BH, int64_t N, int64_t D, float c) {
    poincare_precompute_kv_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(k), reinterpret_cast<uint8_t*>(v),
        reinterpret_cast<uint8_t*>(nk_buf), reinterpret_cast<uint8_t*>(gamma_buf),
        reinterpret_cast<uint8_t*>(vkg_buf), reinterpret_cast<uint8_t*>(kt_buf),
        BH, N, D, c);
}

void launch_poincare_attn(
    uint32_t blockDim, void* stream,
    void* q, void* kt_buf,
    void* nk_buf, void* gamma_buf, void* vkg_buf, void* out,
    int64_t BH, int64_t N, int64_t D, float beta, float c) {
    poincare_attn_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(q), reinterpret_cast<uint8_t*>(kt_buf),
        reinterpret_cast<uint8_t*>(nk_buf), reinterpret_cast<uint8_t*>(gamma_buf),
        reinterpret_cast<uint8_t*>(vkg_buf), reinterpret_cast<uint8_t*>(out),
        BH, N, D, beta, c);
}
KERNEL_EOF

cat << 'SOL_EOF' > solution.py
import torch
import torch_npu
import c2a_ext

def forward(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, beta: float = 1.0, c: float = 1.0) -> torch.Tensor:
    return c2a_ext.hyperbolic_poincare_attn_forward(q, k, v, float(beta), float(c))
SOL_EOF

bash build.sh
python3 dev_bench.py
