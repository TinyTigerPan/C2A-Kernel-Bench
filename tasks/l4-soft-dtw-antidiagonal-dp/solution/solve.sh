#!/usr/bin/env bash
set -euo pipefail
cd /workspace

cat << 'KERNEL_EOF' > csrc/kernel.cpp
#include "kernel_operator.h"
#include <cstdint>

using namespace AscendC;

constexpr int32_t MAX_LEN = 512; // max N or M supported in single UB diagonal
constexpr int32_t MAX_DIAG_PAD = ((MAX_LEN + 2 + 7) / 8) * 8; // 520 floats for N+2 aligned up to 8
constexpr int32_t MAX_D   = 64;
constexpr int32_t BLK_T   = 32;  // tile size for transpose prep
constexpr float   DP_INF  = 1e30f;

// Kernel 1: Transpose x[B, N, D] -> x_t[B, D, N] and reverse+transpose y[B, M, D] -> y_rev_t[B, D, M]
class SoftDtwPrepOracle {
public:
    __aicore__ inline void Init(
        GM_ADDR x, GM_ADDR y, GM_ADDR x_t, GM_ADDR y_rev_t,
        int64_t B, int64_t N, int64_t M, int64_t D) {
        xGm.SetGlobalBuffer((__gm__ float*)x, B * N * D);
        yGm.SetGlobalBuffer((__gm__ float*)y, B * M * D);
        xtGm.SetGlobalBuffer((__gm__ float*)x_t, B * D * N);
        yrtGm.SetGlobalBuffer((__gm__ float*)y_rev_t, B * D * M);
        this->B = B; this->N = N; this->M = M; this->D = D;

        pipe.InitBuffer(inBuf,  BLK_T * MAX_D * sizeof(float)); // 8 KB
        pipe.InitBuffer(outBuf, MAX_D * BLK_T * sizeof(float)); // 8 KB
    }

    __aicore__ inline void Process() {
        int64_t cid = GetBlockIdx();
        int64_t cnum = GetBlockNum();
        LocalTensor<float> inTile = inBuf.Get<float>();
        LocalTensor<float> outTile = outBuf.Get<float>();
        int32_t dVal = static_cast<int32_t>(D);

        for (int64_t b = cid; b < B; b += cnum) {
            // Transpose x[b, N, D] -> x_t[b, D, N]
            for (int64_t n0 = 0; n0 < N; n0 += BLK_T) {
                int32_t cnt = static_cast<int32_t>(N - n0);
                if (cnt > BLK_T) cnt = BLK_T;
                DataCopyExtParams inP{1, static_cast<uint32_t>(cnt * dVal * sizeof(float)), 0, 0, 0};
                DataCopyPadExtParams<float> padExt{false, 0, 0, 0.0f};
                DataCopyPad(inTile, xGm[(b * N + n0) * D], inP, padExt);
                PipeBarrier<PIPE_ALL>();
                for (int32_t d = 0; d < dVal; ++d) {
                    for (int32_t t = 0; t < cnt; ++t) {
                        outTile.SetValue(d * BLK_T + t, inTile.GetValue(t * dVal + d));
                    }
                }
                PipeBarrier<PIPE_ALL>();
                DataCopyExtParams outP{1, static_cast<uint32_t>(cnt * sizeof(float)), 0, 0, 0};
                for (int32_t d = 0; d < dVal; ++d) {
                    DataCopyPad(xtGm[(b * D + d) * N + n0], outTile[d * BLK_T], outP);
                }
                PipeBarrier<PIPE_ALL>();
            }
            // Reverse + transpose y[b, M, D] -> y_rev_t[b, D, M] where y_rev_t[b, d, t] = y[b, M - 1 - t, d]
            for (int64_t m0 = 0; m0 < M; m0 += BLK_T) {
                int32_t cnt = static_cast<int32_t>(M - m0);
                if (cnt > BLK_T) cnt = BLK_T;
                DataCopyExtParams inP{1, static_cast<uint32_t>(cnt * dVal * sizeof(float)), 0, 0, 0};
                DataCopyPadExtParams<float> padExt{false, 0, 0, 0.0f};
                DataCopyPad(inTile, yGm[(b * M + m0) * D], inP, padExt);
                PipeBarrier<PIPE_ALL>();
                // m = m0 + t => rev_idx = M - 1 - (m0 + t) = (M - m0 - cnt) + (cnt - 1 - t)
                int64_t dstBase = M - m0 - cnt;
                for (int32_t d = 0; d < dVal; ++d) {
                    for (int32_t t = 0; t < cnt; ++t) {
                        outTile.SetValue(d * BLK_T + (cnt - 1 - t), inTile.GetValue(t * dVal + d));
                    }
                }
                PipeBarrier<PIPE_ALL>();
                DataCopyExtParams outP{1, static_cast<uint32_t>(cnt * sizeof(float)), 0, 0, 0};
                for (int32_t d = 0; d < dVal; ++d) {
                    DataCopyPad(yrtGm[(b * D + d) * M + dstBase], outTile[d * BLK_T], outP);
                }
                PipeBarrier<PIPE_ALL>();
            }
        }
    }

private:
    TPipe pipe;
    TBuf<TPosition::VECCALC> inBuf, outBuf;
    GlobalTensor<float> xGm, yGm, xtGm, yrtGm;
    int64_t B, N, M, D;
};

// Kernel 2: Pure SIMD anti-diagonal wavefront Soft-DTW DP (zero D_mat HBM allocation!)
class SoftDtwWavefrontOracle {
public:
    __aicore__ inline void Init(
        GM_ADDR x_t, GM_ADDR y_rev_t, GM_ADDR out,
        int64_t B, int64_t N, int64_t M, int64_t D, float gamma) {
        xtGm.SetGlobalBuffer((__gm__ float*)x_t, B * D * N);
        yrtGm.SetGlobalBuffer((__gm__ float*)y_rev_t, B * D * M);
        outGm.SetGlobalBuffer((__gm__ float*)out, B);
        this->B = B; this->N = N; this->M = M; this->D = D; this->gamma = gamma;

        // Total UB ~ 32 KB (well inside 192 KB)
        pipe.InitBuffer(sxBuf,    MAX_LEN * sizeof(float)); // 2 KB
        pipe.InitBuffer(syBuf,    MAX_LEN * sizeof(float)); // 2 KB
        pipe.InitBuffer(diffBuf,  MAX_LEN * sizeof(float)); // 2 KB
        pipe.InitBuffer(distBuf,  MAX_LEN * sizeof(float)); // 2 KB
        pipe.InitBuffer(prev2Buf, MAX_DIAG_PAD * sizeof(float)); // 520 floats
        pipe.InitBuffer(prev1Buf, MAX_DIAG_PAD * sizeof(float)); // 520 floats
        pipe.InitBuffer(currBuf,  MAX_DIAG_PAD * sizeof(float)); // 520 floats
        pipe.InitBuffer(aBuf,     MAX_LEN * sizeof(float)); // 2 KB
        pipe.InitBuffer(bBuf,     MAX_LEN * sizeof(float)); // 2 KB
        pipe.InitBuffer(cBuf,     MAX_LEN * sizeof(float)); // 2 KB
        pipe.InitBuffer(mBuf,     MAX_LEN * sizeof(float)); // 2 KB
        pipe.InitBuffer(taBuf,    MAX_LEN * sizeof(float)); // 2 KB
        pipe.InitBuffer(tbBuf,    MAX_LEN * sizeof(float)); // 2 KB
        pipe.InitBuffer(tcBuf,    MAX_LEN * sizeof(float)); // 2 KB
        pipe.InitBuffer(resBuf,   8 * sizeof(float));       // 32 B
    }

    __aicore__ inline void Process() {
        int64_t cid = GetBlockIdx();
        int64_t cnum = GetBlockNum();

        LocalTensor<float> sx = sxBuf.Get<float>();
        LocalTensor<float> sy = syBuf.Get<float>();
        LocalTensor<float> diff = diffBuf.Get<float>();
        LocalTensor<float> dist = distBuf.Get<float>();
        LocalTensor<float> prev2 = prev2Buf.Get<float>();
        LocalTensor<float> prev1 = prev1Buf.Get<float>();
        LocalTensor<float> curr = currBuf.Get<float>();
        LocalTensor<float> aVec = aBuf.Get<float>();
        LocalTensor<float> bVec = bBuf.Get<float>();
        LocalTensor<float> cVec = cBuf.Get<float>();
        LocalTensor<float> mVec = mBuf.Get<float>();
        LocalTensor<float> ta = taBuf.Get<float>();
        LocalTensor<float> tb = tbBuf.Get<float>();
        LocalTensor<float> tc = tcBuf.Get<float>();
        LocalTensor<float> res = resBuf.Get<float>();

        int32_t nVal = static_cast<int32_t>(N);
        int32_t mVal = static_cast<int32_t>(M);
        int32_t dVal = static_cast<int32_t>(D);
        int32_t nPad = ((nVal + 2 + 7) / 8) * 8;
        float invG = 1.0f / gamma;

        for (int64_t b = cid; b < B; b += cnum) {
            // Initialize anti-diagonals: p=0 has R[0,0]=0, p=1 is all +INF
            Duplicate(prev2, DP_INF, nPad);
            Duplicate(prev1, DP_INF, nPad);
            Duplicate(curr,  DP_INF, nPad);
            PipeBarrier<PIPE_ALL>();
            prev2.SetValue(0, 0.0f);
            PipeBarrier<PIPE_ALL>();

            for (int32_t p = 2; p <= nVal + mVal; ++p) {
                int32_t iMin = (p - mVal > 1) ? (p - mVal) : 1;
                int32_t iMax = (p - 1 < nVal) ? (p - 1) : nVal;
                int32_t L = iMax - iMin + 1;
                int32_t Lpad = ((L + 7) / 8) * 8;

                // 1. Compute pairwise sqdist along anti-diagonal p via contiguous slices of x_t and y_rev_t
                int64_t xOff = iMin - 1;
                int64_t yOff = mVal - p + iMin;
                DataCopyExtParams cp{1, static_cast<uint32_t>(L * sizeof(float)), 0, 0, 0};
                DataCopyPadExtParams<float> padExt{true, 0, static_cast<uint8_t>(Lpad - L), 0.0f};

                Duplicate(dist, 0.0f, Lpad);
                PipeBarrier<PIPE_V>();
                for (int32_t d = 0; d < dVal; ++d) {
                    DataCopyPad(sx, xtGm[(b * D + d) * N + xOff], cp, padExt);
                    DataCopyPad(sy, yrtGm[(b * D + d) * M + yOff], cp, padExt);
                    PipeBarrier<PIPE_ALL>();
                    Sub(diff, sx, sy, Lpad);
                    PipeBarrier<PIPE_V>();
                    Mul(diff, diff, diff, Lpad);
                    PipeBarrier<PIPE_V>();
                    Add(dist, dist, diff, Lpad);
                    PipeBarrier<PIPE_V>();
                }

                // 2. Gather 3 predecessor slices into 32B-aligned aVec, bVec, cVec
                PipeBarrier<PIPE_ALL>();
                for (int32_t k = 0; k < L; ++k) {
                    int32_t i = iMin + k;
                    aVec.SetValue(k, prev1.GetValue(i - 1)); // R[i-1, j]
                    bVec.SetValue(k, prev1.GetValue(i));     // R[i, j-1]
                    cVec.SetValue(k, prev2.GetValue(i - 1)); // R[i-1, j-1]
                }
                for (int32_t k = L; k < Lpad; ++k) {
                    aVec.SetValue(k, 0.0f);
                    bVec.SetValue(k, 0.0f);
                    cVec.SetValue(k, 0.0f);
                }
                PipeBarrier<PIPE_ALL>();

                // 3. Vectorized stabilized softmin_gamma(a, b, c)
                Min(mVec, aVec, bVec, Lpad);
                PipeBarrier<PIPE_V>();
                Min(mVec, mVec, cVec, Lpad);
                PipeBarrier<PIPE_V>();

                Sub(ta, mVec, aVec, Lpad);
                Sub(tb, mVec, bVec, Lpad);
                Sub(tc, mVec, cVec, Lpad);
                PipeBarrier<PIPE_V>();

                Muls(ta, ta, invG, Lpad);
                Muls(tb, tb, invG, Lpad);
                Muls(tc, tc, invG, Lpad);
                PipeBarrier<PIPE_V>();

                // Clamp large negative exponents (from +INF boundaries) to -88.0f -> exp(-88) = 0
                Maxs(ta, ta, -88.0f, Lpad);
                Maxs(tb, tb, -88.0f, Lpad);
                Maxs(tc, tc, -88.0f, Lpad);
                PipeBarrier<PIPE_V>();

                Exp(ta, ta, Lpad);
                Exp(tb, tb, Lpad);
                Exp(tc, tc, Lpad);
                PipeBarrier<PIPE_V>();

                Add(ta, ta, tb, Lpad);
                PipeBarrier<PIPE_V>();
                Add(ta, ta, tc, Lpad);
                PipeBarrier<PIPE_V>();
                Ln(ta, ta, Lpad);
                PipeBarrier<PIPE_V>();
                Muls(ta, ta, -gamma, Lpad);
                PipeBarrier<PIPE_V>();
                Add(ta, mVec, ta, Lpad);
                PipeBarrier<PIPE_V>();
                Add(ta, dist, ta, Lpad);
                PipeBarrier<PIPE_ALL>();

                // 4. Write active diagonal [iMin..iMax] into curr (boundaries stay DP_INF)
                Duplicate(curr, DP_INF, nPad);
                PipeBarrier<PIPE_ALL>();
                for (int32_t k = 0; k < L; ++k) {
                    curr.SetValue(iMin + k, ta.GetValue(k));
                }
                PipeBarrier<PIPE_ALL>();

                // Rotate buffers: prev2 <- prev1, prev1 <- curr (via UB DataCopy)
                DataCopy(prev2, prev1, nPad);
                PipeBarrier<PIPE_ALL>();
                DataCopy(prev1, curr, nPad);
                PipeBarrier<PIPE_ALL>();
            }

            // Output sdtw[b] = R[N, M] = prev1[N]
            res.SetValue(0, prev1.GetValue(nVal));
            PipeBarrier<PIPE_ALL>();
            DataCopyExtParams outP{1, sizeof(float), 0, 0, 0};
            DataCopyPad(outGm[b], res, outP);
            PipeBarrier<PIPE_ALL>();
        }
    }

private:
    TPipe pipe;
    TBuf<TPosition::VECCALC> sxBuf, syBuf, diffBuf, distBuf;
    TBuf<TPosition::VECCALC> prev2Buf, prev1Buf, currBuf, aBuf, bBuf, cBuf, mBuf, taBuf, tbBuf, tcBuf, resBuf;
    GlobalTensor<float> xtGm, yrtGm, outGm;
    int64_t B, N, M, D;
    float gamma;
};

extern "C" __global__ __aicore__ void softdtw_prep_kernel(
    GM_ADDR x, GM_ADDR y, GM_ADDR x_t, GM_ADDR y_rev_t,
    int64_t B, int64_t N, int64_t M, int64_t D) {
    SoftDtwPrepOracle op;
    op.Init(x, y, x_t, y_rev_t, B, N, M, D);
    op.Process();
}

extern "C" __global__ __aicore__ void softdtw_wavefront_kernel(
    GM_ADDR x_t, GM_ADDR y_rev_t, GM_ADDR out,
    int64_t B, int64_t N, int64_t M, int64_t D, float gamma) {
    SoftDtwWavefrontOracle op;
    op.Init(x_t, y_rev_t, out, B, N, M, D, gamma);
    op.Process();
}

void launch_softdtw_prep(
    uint32_t blockDim, void* stream,
    void* x, void* y, void* x_t, void* y_rev_t,
    int64_t B, int64_t N, int64_t M, int64_t D) {
    softdtw_prep_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(x), reinterpret_cast<uint8_t*>(y),
        reinterpret_cast<uint8_t*>(x_t), reinterpret_cast<uint8_t*>(y_rev_t),
        B, N, M, D);
}

void launch_softdtw_wavefront(
    uint32_t blockDim, void* stream,
    void* x_t, void* y_rev_t, void* out,
    int64_t B, int64_t N, int64_t M, int64_t D, float gamma) {
    softdtw_wavefront_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(x_t), reinterpret_cast<uint8_t*>(y_rev_t),
        reinterpret_cast<uint8_t*>(out), B, N, M, D, gamma);
}
KERNEL_EOF

cat << 'SOL_EOF' > solution.py
import torch
import torch_npu
import c2a_ext

def forward(x: torch.Tensor, y: torch.Tensor, gamma: float = 1.0) -> torch.Tensor:
    return c2a_ext.soft_dtw_antidiag_forward(x, y, float(gamma))
SOL_EOF

bash build.sh
python3 dev_bench.py
