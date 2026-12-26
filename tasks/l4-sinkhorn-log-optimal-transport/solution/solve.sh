#!/usr/bin/env bash
set -euo pipefail
cd /workspace

cat << 'KERNEL_EOF' > csrc/kernel.cpp
#include "kernel_operator.h"
#include <cstdint>

using namespace AscendC;

constexpr int32_t MAX_D = 64;
constexpr int32_t PREP_TILE = 64;
constexpr int32_t BQ = 32;
constexpr int32_t BK = 128;

// Kernel 1 (run ONCE before n_iters): precompute pts/eps, pts_T[B, D, N], -0.5*||pts||^2/eps, and base_bias = -0.5*||pts||^2/eps + log_w
class SinkhornPrepOracle {
public:
    __aicore__ inline void Init(
        GM_ADDR pts, GM_ADDR log_w, GM_ADDR pts_scaled, GM_ADDR pts_t, GM_ADDR base_bias, GM_ADDR src_bias,
        int64_t B, int64_t N, int64_t D, float eps) {
        ptsGm.SetGlobalBuffer((__gm__ float*)pts, B * N * D);
        logwGm.SetGlobalBuffer((__gm__ float*)log_w, B * N);
        scGm.SetGlobalBuffer((__gm__ float*)pts_scaled, B * N * D);
        tGm.SetGlobalBuffer((__gm__ float*)pts_t, B * D * N);
        bbGm.SetGlobalBuffer((__gm__ float*)base_bias, B * N);
        sbGm.SetGlobalBuffer((__gm__ float*)src_bias, B * N);
        this->B = B; this->N = N; this->D = D; this->eps = eps;

        pipe.InitBuffer(inBuf,   PREP_TILE * MAX_D * sizeof(float)); // 16 KB
        pipe.InitBuffer(sqBuf,   PREP_TILE * MAX_D * sizeof(float)); // 16 KB
        pipe.InitBuffer(trBuf,   MAX_D * PREP_TILE * sizeof(float)); // 16 KB
        pipe.InitBuffer(n2Buf,   PREP_TILE * sizeof(float));         // 256 B
        pipe.InitBuffer(lwBuf,   PREP_TILE * sizeof(float));         // 256 B
        pipe.InitBuffer(bbBuf,   PREP_TILE * sizeof(float));         // 256 B
    }

    __aicore__ inline void Process() {
        int64_t cid = GetBlockIdx();
        int64_t cnum = GetBlockNum();
        int64_t tilesPerB = (N + PREP_TILE - 1) / PREP_TILE;
        int64_t total = B * tilesPerB;

        LocalTensor<float> inLoc = inBuf.Get<float>();
        LocalTensor<float> sqLoc = sqBuf.Get<float>();
        LocalTensor<float> trLoc = trBuf.Get<float>();
        LocalTensor<float> n2Loc = n2Buf.Get<float>();
        LocalTensor<float> lwLoc = lwBuf.Get<float>();
        LocalTensor<float> bbLoc = bbBuf.Get<float>();

        int32_t dVal = static_cast<int32_t>(D);
        int32_t repStride = dVal / 8;
        float invEps = 1.0f / eps;
        DataCopyPadExtParams<float> noPad{false, 0, 0, 0.0f};

        for (int64_t tid = cid; tid < total; tid += cnum) {
            int64_t b = tid / tilesPerB;
            int64_t i0 = (tid % tilesPerB) * PREP_TILE;
            int32_t cnt = static_cast<int32_t>(N - i0);
            if (cnt > PREP_TILE) cnt = PREP_TILE;

            int64_t off = (b * N + i0) * D;
            DataCopy(inLoc, ptsGm[off], cnt * dVal);
            Duplicate(lwLoc, 0.0f, PREP_TILE);
            PipeBarrier<PIPE_ALL>();
            DataCopyExtParams cp{1, static_cast<uint32_t>(cnt * sizeof(float)), 0, 0, 0};
            DataCopyPad(lwLoc, logwGm[b * N + i0], cp, noPad);
            PipeBarrier<PIPE_ALL>();

            // Transpose raw pts[cnt, D] -> trLoc[D, PREP_TILE] ONCE
            for (int32_t d = 0; d < dVal; ++d) {
                for (int32_t i = 0; i < cnt; ++i) {
                    trLoc.SetValue(d * PREP_TILE + i, inLoc.GetValue(i * dVal + d));
                }
            }
            PipeBarrier<PIPE_ALL>();
            for (int32_t d = 0; d < dVal; ++d) {
                DataCopyPad(tGm[(b * D + d) * N + i0], trLoc[d * PREP_TILE], cp);
            }

            // Norm squared -> src_bias = -0.5 * ||x||^2 / eps; base_bias = src_bias + log_w
            Mul(sqLoc, inLoc, inLoc, cnt * dVal);
            PipeBarrier<PIPE_V>();
            WholeReduceSum<float>(n2Loc, sqLoc, dVal, cnt, 1, 1, repStride);
            PipeBarrier<PIPE_V>();
            Muls(n2Loc, n2Loc, -0.5f * invEps, PREP_TILE);
            PipeBarrier<PIPE_V>();
            Add(bbLoc, n2Loc, lwLoc, PREP_TILE);
            PipeBarrier<PIPE_V>();
            Muls(inLoc, inLoc, invEps, cnt * dVal);
            PipeBarrier<PIPE_ALL>();

            DataCopy(scGm[off], inLoc, cnt * dVal);
            DataCopyPad(sbGm[b * N + i0], n2Loc, cp);
            DataCopyPad(bbGm[b * N + i0], bbLoc, cp);
            PipeBarrier<PIPE_ALL>();
        }
    }

private:
    TPipe pipe;
    TBuf<TPosition::VECCALC> inBuf, sqBuf, trBuf, n2Buf, lwBuf, bbBuf;
    GlobalTensor<float> ptsGm, logwGm, scGm, tGm, bbGm, sbGm;
    int64_t B, N, D;
    float eps;
};

// Kernel 2: High-throughput 4-query batched 128-wide SIMD online LSE Sinkhorn update
class SinkhornLseStepOracle {
public:
    __aicore__ inline void Init(
        GM_ADDR src_scaled, GM_ADDR src_bias,
        GM_ADDR dst_t, GM_ADDR pot_dst, GM_ADDR dst_base_bias, GM_ADDR pot_src_out,
        int64_t B, int64_t N_src, int64_t N_dst, int64_t D, float eps) {
        srcGm.SetGlobalBuffer((__gm__ float*)src_scaled, B * N_src * D);
        sbGm.SetGlobalBuffer((__gm__ float*)src_bias, B * N_src);
        dstTGm.SetGlobalBuffer((__gm__ float*)dst_t, B * D * N_dst);
        potGm.SetGlobalBuffer((__gm__ float*)pot_dst, B * N_dst);
        dbbGm.SetGlobalBuffer((__gm__ float*)dst_base_bias, B * N_dst);
        outGm.SetGlobalBuffer((__gm__ float*)pot_src_out, B * N_src);
        this->B = B; this->N_src = N_src; this->N_dst = N_dst; this->D = D; this->eps = eps;

        // Total UB ~ 48 KB (well inside 192 KB)
        pipe.InitBuffer(srcBuf,   BQ * MAX_D * sizeof(float)); // 8 KB
        pipe.InitBuffer(sbBuf,    BQ * sizeof(float));         // 128 B
        pipe.InitBuffer(dstTBuf,  MAX_D * BK * sizeof(float)); // 32 KB
        pipe.InitBuffer(potBuf,   BK * sizeof(float));         // 512 B
        pipe.InitBuffer(biasBuf,  BK * sizeof(float));         // 512 B
        pipe.InitBuffer(val4Buf,  4 * BK * sizeof(float));     // 2 KB
        pipe.InitBuffer(pBuf,     BK * sizeof(float));         // 512 B
        pipe.InitBuffer(tmpBuf,   BK * sizeof(float));         // 512 B
        pipe.InitBuffer(workBuf,  BK * sizeof(float));         // 512 B
        pipe.InitBuffer(outBuf,   BQ * sizeof(float));         // 128 B
    }

    __aicore__ inline void Process() {
        int64_t cid = GetBlockIdx();
        int64_t cnum = GetBlockNum();
        int64_t tilesPerB = (N_src + BQ - 1) / BQ;
        int64_t total = B * tilesPerB;

        LocalTensor<float> srcBlk = srcBuf.Get<float>();
        LocalTensor<float> sbVec = sbBuf.Get<float>();
        LocalTensor<float> dstT = dstTBuf.Get<float>();
        LocalTensor<float> potVec = potBuf.Get<float>();
        LocalTensor<float> biasVec = biasBuf.Get<float>();
        LocalTensor<float> val4 = val4Buf.Get<float>();
        LocalTensor<float> pVec = pBuf.Get<float>();
        LocalTensor<float> tmpVec = tmpBuf.Get<float>();
        LocalTensor<float> workVec = workBuf.Get<float>();
        LocalTensor<float> outVec = outBuf.Get<float>();

        int32_t dVal = static_cast<int32_t>(D);
        float invEps = 1.0f / eps;
        DataCopyPadExtParams<float> noPad{false, 0, 0, 0.0f};

        float xBias[BQ];
        float rowMax[BQ];
        float rowSum[BQ];

        for (int64_t tid = cid; tid < total; tid += cnum) {
            int64_t b = tid / tilesPerB;
            int64_t i0 = (tid % tilesPerB) * BQ;
            int32_t qCnt = static_cast<int32_t>(N_src - i0);
            if (qCnt > BQ) qCnt = BQ;

            DataCopy(srcBlk, srcGm[(b * N_src + i0) * D], qCnt * dVal);
            Duplicate(sbVec, 0.0f, BQ);
            PipeBarrier<PIPE_ALL>();
            DataCopyExtParams qCp{1, static_cast<uint32_t>(qCnt * sizeof(float)), 0, 0, 0};
            DataCopyPad(sbVec, sbGm[b * N_src + i0], qCp, noPad);
            PipeBarrier<PIPE_ALL>();

            for (int32_t qi = 0; qi < qCnt; ++qi) {
                xBias[qi] = sbVec.GetValue(qi);
                rowMax[qi] = -1e30f;
                rowSum[qi] = 0.0f;
            }

            for (int64_t j0 = 0; j0 < N_dst; j0 += BK) {
                int32_t kCnt = static_cast<int32_t>(N_dst - j0);
                if (kCnt > BK) kCnt = BK;

                Duplicate(potVec, 0.0f, BK);
                Duplicate(biasVec, 0.0f, BK);
                if (kCnt < BK) {
                    Duplicate(dstT, 0.0f, dVal * BK);
                }
                PipeBarrier<PIPE_ALL>();

                DataCopyExtParams kCp{1, static_cast<uint32_t>(kCnt * sizeof(float)), 0, 0, 0};
                DataCopyPad(potVec, potGm[b * N_dst + j0], kCp, noPad);
                DataCopyPad(biasVec, dbbGm[b * N_dst + j0], kCp, noPad);
                for (int32_t d = 0; d < dVal; ++d) {
                    DataCopyPad(dstT[d * BK], dstTGm[(b * D + d) * N_dst + j0], kCp, noPad);
                }
                PipeBarrier<PIPE_ALL>();

                // biasVec = dst_base_bias + pot_dst * invEps
                Axpy(biasVec, potVec, invEps, BK);
                PipeBarrier<PIPE_V>();

                for (int32_t qi0 = 0; qi0 < qCnt; qi0 += 4) {
                    int32_t bqCur = qCnt - qi0;
                    if (bqCur > 4) bqCur = 4;

                    for (int32_t r = 0; r < bqCur; ++r) {
                        Adds(val4[r * BK], biasVec, xBias[qi0 + r], BK);
                    }
                    PipeBarrier<PIPE_V>();

                    if (bqCur == 4) {
                        for (int32_t d = 0; d < dVal; ++d) {
                            float x0 = srcBlk.GetValue((qi0 + 0) * dVal + d);
                            float x1 = srcBlk.GetValue((qi0 + 1) * dVal + d);
                            float x2 = srcBlk.GetValue((qi0 + 2) * dVal + d);
                            float x3 = srcBlk.GetValue((qi0 + 3) * dVal + d);
                            Axpy(val4[0 * BK], dstT[d * BK], x0, BK);
                            Axpy(val4[1 * BK], dstT[d * BK], x1, BK);
                            Axpy(val4[2 * BK], dstT[d * BK], x2, BK);
                            Axpy(val4[3 * BK], dstT[d * BK], x3, BK);
                            PipeBarrier<PIPE_V>();
                        }
                    } else {
                        for (int32_t d = 0; d < dVal; ++d) {
                            for (int32_t r = 0; r < bqCur; ++r) {
                                float xv = srcBlk.GetValue((qi0 + r) * dVal + d);
                                Axpy(val4[r * BK], dstT[d * BK], xv, BK);
                            }
                            PipeBarrier<PIPE_V>();
                        }
                    }
                    PipeBarrier<PIPE_ALL>();

                    for (int32_t r = 0; r < bqCur; ++r) {
                        int32_t qi = qi0 + r;
                        LocalTensor<float> vRow = val4[r * BK];
                        if (kCnt < BK) {
                            for (int32_t jj = kCnt; jj < BK; ++jj) vRow.SetValue(jj, -1e30f);
                            PipeBarrier<PIPE_ALL>();
                        }
                        ReduceMax<float>(tmpVec, vRow, workVec, BK, false);
                        PipeBarrier<PIPE_ALL>();
                        float tMax = tmpVec.GetValue(0);

                        float newMax = (rowMax[qi] > tMax) ? rowMax[qi] : tMax;
                        if (rowSum[qi] > 0.0f) {
                            Duplicate(tmpVec, rowMax[qi] - newMax, 8);
                            PipeBarrier<PIPE_V>();
                            Exp(tmpVec, tmpVec, 8);
                            PipeBarrier<PIPE_ALL>();
                            rowSum[qi] *= tmpVec.GetValue(0);
                        }
                        Adds(vRow, vRow, -newMax, BK);
                        PipeBarrier<PIPE_V>();
                        Maxs(vRow, vRow, -88.0f, BK);
                        PipeBarrier<PIPE_V>();
                        Exp(pVec, vRow, BK);
                        PipeBarrier<PIPE_V>();
                        ReduceSum<float>(tmpVec, pVec, workVec, BK);
                        PipeBarrier<PIPE_ALL>();
                        rowSum[qi] += tmpVec.GetValue(0);
                        rowMax[qi] = newMax;
                    }
                }
            }

            for (int32_t qi = 0; qi < qCnt; ++qi) {
                tmpVec.SetValue(qi, rowSum[qi]);
                outVec.SetValue(qi, rowMax[qi]);
            }
            for (int32_t qi = qCnt; qi < BQ; ++qi) {
                tmpVec.SetValue(qi, 1.0f);
                outVec.SetValue(qi, 0.0f);
            }
            PipeBarrier<PIPE_ALL>();
            Ln(tmpVec, tmpVec, BQ);
            PipeBarrier<PIPE_V>();
            Add(outVec, outVec, tmpVec, BQ);
            PipeBarrier<PIPE_V>();
            Muls(outVec, outVec, -eps, BQ);
            PipeBarrier<PIPE_ALL>();

            DataCopyExtParams outP{1, static_cast<uint32_t>(qCnt * sizeof(float)), 0, 0, 0};
            DataCopyPad(outGm[b * N_src + i0], outVec, outP);
            PipeBarrier<PIPE_ALL>();
        }
    }

private:
    TPipe pipe;
    TBuf<TPosition::VECCALC> srcBuf, sbBuf, dstTBuf, potBuf, biasBuf, val4Buf, pBuf, tmpBuf, workBuf, outBuf;
    GlobalTensor<float> srcGm, sbGm, dstTGm, potGm, dbbGm, outGm;
    int64_t B, N_src, N_dst, D;
    float eps;
};

extern "C" __global__ __aicore__ void sinkhorn_prep_kernel(
    GM_ADDR pts, GM_ADDR log_w, GM_ADDR pts_scaled, GM_ADDR pts_t, GM_ADDR base_bias, GM_ADDR src_bias,
    int64_t B, int64_t N, int64_t D, float eps) {
    SinkhornPrepOracle op;
    op.Init(pts, log_w, pts_scaled, pts_t, base_bias, src_bias, B, N, D, eps);
    op.Process();
}

extern "C" __global__ __aicore__ void sinkhorn_lse_step_kernel(
    GM_ADDR src_scaled, GM_ADDR src_bias,
    GM_ADDR dst_t, GM_ADDR pot_dst, GM_ADDR dst_base_bias, GM_ADDR pot_src_out,
    int64_t B, int64_t N_src, int64_t N_dst, int64_t D, float eps) {
    SinkhornLseStepOracle op;
    op.Init(src_scaled, src_bias, dst_t, pot_dst, dst_base_bias, pot_src_out, B, N_src, N_dst, D, eps);
    op.Process();
}

void launch_sinkhorn_prep(
    uint32_t blockDim, void* stream,
    void* pts, void* log_w, void* pts_scaled, void* pts_t, void* base_bias, void* src_bias,
    int64_t B, int64_t N, int64_t D, float eps) {
    sinkhorn_prep_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(pts), reinterpret_cast<uint8_t*>(log_w),
        reinterpret_cast<uint8_t*>(pts_scaled), reinterpret_cast<uint8_t*>(pts_t),
        reinterpret_cast<uint8_t*>(base_bias), reinterpret_cast<uint8_t*>(src_bias),
        B, N, D, eps);
}

void launch_sinkhorn_lse_step(
    uint32_t blockDim, void* stream,
    void* src_scaled, void* src_bias,
    void* dst_t, void* pot_dst, void* dst_base_bias, void* pot_src_out,
    int64_t B, int64_t N_src, int64_t N_dst, int64_t D, float eps) {
    sinkhorn_lse_step_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(src_scaled), reinterpret_cast<uint8_t*>(src_bias),
        reinterpret_cast<uint8_t*>(dst_t), reinterpret_cast<uint8_t*>(pot_dst),
        reinterpret_cast<uint8_t*>(dst_base_bias), reinterpret_cast<uint8_t*>(pot_src_out),
        B, N_src, N_dst, D, eps);
}
KERNEL_EOF

cat << 'SOL_EOF' > solution.py
import torch
import torch_npu
import c2a_ext

def forward(x: torch.Tensor, y: torch.Tensor, log_a: torch.Tensor, log_b: torch.Tensor,
            eps: float = 0.1, n_iters: int = 10):
    return c2a_ext.sinkhorn_log_ot_forward(x, y, log_a, log_b, float(eps), int(n_iters))
SOL_EOF

bash build.sh
python3 dev_bench.py
