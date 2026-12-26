#!/usr/bin/env bash
set -euo pipefail
cd /workspace

cat << 'KERNEL_EOF' > csrc/kernel.cpp
#include "kernel_operator.h"
#include <cstdint>

using namespace AscendC;

// Vectorize V=64 independent sequences simultaneously across the 256B FP32 vector unit
// (all scores <= 10^5 are 100% bit-exact integers in FP32).
constexpr int32_t VEC_B = 64;
constexpr int32_t MAX_SLOTS = 132;   // 2*band_w + 2 <= 132 for band_w <= 64
constexpr int32_t TILE_L = 32;
constexpr int32_t MAX_T_WIN = TILE_L + 128; // 160 positions per target window

class SmithWatermanBandedKernel {
public:
    __aicore__ inline SmithWatermanBandedKernel() {}

    __aicore__ inline void Init(
        GM_ADDR query, GM_ADDR target, GM_ADDR max_score, GM_ADDR end_pos,
        int32_t B, int32_t L,
        int32_t match_score, int32_t mismatch_pen,
        int32_t gap_open, int32_t gap_ext, int32_t band_w) {
        qGm.SetGlobalBuffer((__gm__ uint8_t*)query, static_cast<int64_t>(B) * L);
        tGm.SetGlobalBuffer((__gm__ uint8_t*)target, static_cast<int64_t>(B) * L);
        scoreGm.SetGlobalBuffer((__gm__ int32_t*)max_score, B);
        posGm.SetGlobalBuffer((__gm__ int32_t*)end_pos, static_cast<int64_t>(B) * 2);

        this->B = B;
        this->L = L;
        this->fMatch = static_cast<float>(match_score);
        this->fMismatch = static_cast<float>(mismatch_pen);
        this->fGapOpen = static_cast<float>(gap_open);
        this->fGapExt = static_cast<float>(gap_ext);
        this->bandW = band_w;

        pipe.InitBuffer(hPrevBuf, MAX_SLOTS * VEC_B * sizeof(float)); // 33.8 KB
        pipe.InitBuffer(fPrevBuf, MAX_SLOTS * VEC_B * sizeof(float)); // 33.8 KB
        pipe.InitBuffer(qTransBuf, TILE_L * VEC_B * sizeof(float));   // 8 KB
        pipe.InitBuffer(tTransBuf, MAX_T_WIN * VEC_B * sizeof(float));// 40 KB
        pipe.InitBuffer(rawRowBuf, MAX_T_WIN * sizeof(uint8_t));      // 160 B

        pipe.InitBuffer(eValBuf, VEC_B * sizeof(float));
        pipe.InitBuffer(hLeftBuf, VEC_B * sizeof(float));
        pipe.InitBuffer(eCurBuf, VEC_B * sizeof(float));
        pipe.InitBuffer(fCurBuf, VEC_B * sizeof(float));
        pipe.InitBuffer(hCurBuf, VEC_B * sizeof(float));
        pipe.InitBuffer(subBuf, VEC_B * sizeof(float));
        pipe.InitBuffer(t0Buf, VEC_B * sizeof(float));
        pipe.InitBuffer(t1Buf, VEC_B * sizeof(float));
        pipe.InitBuffer(matchBuf, VEC_B * sizeof(float));
        pipe.InitBuffer(mismatchBuf, VEC_B * sizeof(float));
        pipe.InitBuffer(bestScoreBuf, VEC_B * sizeof(float));
        pipe.InitBuffer(bestIBuf, VEC_B * sizeof(float));
        pipe.InitBuffer(bestJBuf, VEC_B * sizeof(float));
        pipe.InitBuffer(curIBuf, VEC_B * sizeof(float));
        pipe.InitBuffer(curJBuf, VEC_B * sizeof(float));
        pipe.InitBuffer(cmpMaskBuf, 64); // 64 bytes (512 bits >= 64 bits)
        pipe.InitBuffer(outScoreBuf, VEC_B * sizeof(int32_t));
        pipe.InitBuffer(outIBuf, VEC_B * sizeof(int32_t));
        pipe.InitBuffer(outJBuf, VEC_B * sizeof(int32_t));
        pipe.InitBuffer(outPosBuf, VEC_B * 2 * sizeof(int32_t));
    }

    __aicore__ inline void Process() {
        int32_t coreIdx = GetBlockIdx();
        int32_t coreNum = GetBlockNum();
        int32_t W = 2 * bandW + 1;

        LocalTensor<float> hPrev = hPrevBuf.Get<float>();
        LocalTensor<float> fPrev = fPrevBuf.Get<float>();
        LocalTensor<float> qTrans = qTransBuf.Get<float>();
        LocalTensor<float> tTrans = tTransBuf.Get<float>();
        LocalTensor<uint8_t> rawRow = rawRowBuf.Get<uint8_t>();

        LocalTensor<float> eVal = eValBuf.Get<float>();
        LocalTensor<float> hLeft = hLeftBuf.Get<float>();
        LocalTensor<float> eCur = eCurBuf.Get<float>();
        LocalTensor<float> fCur = fCurBuf.Get<float>();
        LocalTensor<float> hCur = hCurBuf.Get<float>();
        LocalTensor<float> sub = subBuf.Get<float>();
        LocalTensor<float> t0 = t0Buf.Get<float>();
        LocalTensor<float> t1 = t1Buf.Get<float>();
        LocalTensor<float> matchVec = matchBuf.Get<float>();
        LocalTensor<float> mismatchVec = mismatchBuf.Get<float>();
        LocalTensor<float> bestScore = bestScoreBuf.Get<float>();
        LocalTensor<float> bestI = bestIBuf.Get<float>();
        LocalTensor<float> bestJ = bestJBuf.Get<float>();
        LocalTensor<float> curI = curIBuf.Get<float>();
        LocalTensor<float> curJ = curJBuf.Get<float>();
        LocalTensor<uint8_t> cmpMask = cmpMaskBuf.Get<uint8_t>();
        LocalTensor<int32_t> outScore = outScoreBuf.Get<int32_t>();
        LocalTensor<int32_t> outI = outIBuf.Get<int32_t>();
        LocalTensor<int32_t> outJ = outJBuf.Get<int32_t>();
        LocalTensor<int32_t> outPos = outPosBuf.Get<int32_t>();

        Duplicate(matchVec, fMatch, VEC_B);
        Duplicate(mismatchVec, fMismatch, VEC_B);
        PipeBarrier<PIPE_V>();

        DataCopyPadExtParams<uint8_t> padU8{false, 0, 0, 0};

        for (int32_t b0 = coreIdx * VEC_B; b0 < B; b0 += coreNum * VEC_B) {
            int32_t nb = (B - b0 < VEC_B) ? (B - b0) : VEC_B;

            Duplicate(hPrev, 0.0f, (W + 1) * VEC_B);
            Duplicate(fPrev, 0.0f, (W + 1) * VEC_B);
            Duplicate(bestScore, 0.0f, VEC_B);
            Duplicate(bestI, 0.0f, VEC_B);
            Duplicate(bestJ, 0.0f, VEC_B);
            PipeBarrier<PIPE_ALL>();

            for (int32_t i_blk = 1; i_blk <= L; i_blk += TILE_L) {
                int32_t i_hi = i_blk + TILE_L - 1;
                if (i_hi > L) i_hi = L;
                int32_t q_len = i_hi - i_blk + 1;

                int32_t j_win_lo = i_blk - bandW;
                if (j_win_lo < 1) j_win_lo = 1;
                int32_t j_win_hi = i_hi + bandW;
                if (j_win_hi > L) j_win_hi = L;
                int32_t t_len = j_win_hi - j_win_lo + 1;

                // Load and transpose query[b0..b0+nb, i_blk-1 .. i_hi-1] -> qTrans[q_off * VEC_B + lane]
                DataCopyExtParams qCp{1, static_cast<uint32_t>(q_len), 0, 0, 0};
                DataCopyExtParams tCp{1, static_cast<uint32_t>(t_len), 0, 0, 0};
                for (int32_t lane = 0; lane < nb; ++lane) {
                    int64_t rowBase = static_cast<int64_t>(b0 + lane) * L;
                    DataCopyPad(rawRow, qGm[rowBase + (i_blk - 1)], qCp, padU8);
                    PipeBarrier<PIPE_ALL>();
                    for (int32_t p = 0; p < q_len; ++p) {
                        qTrans.SetValue(p * VEC_B + lane, static_cast<float>(static_cast<int32_t>(rawRow.GetValue(p))));
                    }
                    DataCopyPad(rawRow, tGm[rowBase + (j_win_lo - 1)], tCp, padU8);
                    PipeBarrier<PIPE_ALL>();
                    for (int32_t p = 0; p < t_len; ++p) {
                        tTrans.SetValue(p * VEC_B + lane, static_cast<float>(static_cast<int32_t>(rawRow.GetValue(p))));
                    }
                }
                PipeBarrier<PIPE_ALL>();

                for (int32_t i = i_blk; i <= i_hi; ++i) {
                    int32_t j_start = i - bandW;
                    if (j_start < 1) j_start = 1;
                    int32_t j_end = i + bandW;
                    if (j_end > L) j_end = L;

                    LocalTensor<float> qVec = qTrans[(i - i_blk) * VEC_B];
                    Duplicate(curI, static_cast<float>(i), VEC_B);
                    Duplicate(eVal, 0.0f, VEC_B);
                    Duplicate(hLeft, 0.0f, VEC_B);
                    PipeBarrier<PIPE_V>();

                    for (int32_t j = j_start; j <= j_end; ++j) {
                        int32_t k = j - i + bandW;
                        LocalTensor<float> tVec = tTrans[(j - j_win_lo) * VEC_B];

                        // sub = (q == t) ? fMatch : fMismatch
                        Compare(cmpMask, qVec, tVec, CMPMODE::EQ, VEC_B);
                        PipeBarrier<PIPE_V>();
                        Select(sub, cmpMask, matchVec, mismatchVec, SELMODE::VSEL_TENSOR_TENSOR_MODE, VEC_B);
                        PipeBarrier<PIPE_V>();

                        // E_cur = max(0, h_left + gap_open, e_val + gap_ext)
                        if (j == j_start) {
                            Duplicate(eCur, 0.0f, VEC_B);
                        } else {
                            Adds(t0, hLeft, fGapOpen, VEC_B);
                            Adds(t1, eVal, fGapExt, VEC_B);
                            PipeBarrier<PIPE_V>();
                            Max(eCur, t0, t1, VEC_B);
                            PipeBarrier<PIPE_V>();
                            Maxs(eCur, eCur, 0.0f, VEC_B);
                        }

                        // F_cur = max(0, h_up + gap_open, f_up + gap_ext)
                        if (i == 1 || k + 1 >= W) {
                            Duplicate(fCur, 0.0f, VEC_B);
                        } else {
                            Adds(t0, hPrev[(k + 1) * VEC_B], fGapOpen, VEC_B);
                            Adds(t1, fPrev[(k + 1) * VEC_B], fGapExt, VEC_B);
                            PipeBarrier<PIPE_V>();
                            Max(fCur, t0, t1, VEC_B);
                            PipeBarrier<PIPE_V>();
                            Maxs(fCur, fCur, 0.0f, VEC_B);
                        }
                        PipeBarrier<PIPE_V>();

                        // H_cur = max(0, h_diag + sub, e_cur, f_cur)
                        Add(t0, hPrev[k * VEC_B], sub, VEC_B);
                        PipeBarrier<PIPE_V>();
                        Max(hCur, t0, eCur, VEC_B);
                        PipeBarrier<PIPE_V>();
                        Max(hCur, hCur, fCur, VEC_B);
                        PipeBarrier<PIPE_V>();
                        Maxs(hCur, hCur, 0.0f, VEC_B);
                        PipeBarrier<PIPE_V>();

                        // Update H_prev[k], F_prev[k], hLeft, eVal
                        Adds(hPrev[k * VEC_B], hCur, 0.0f, VEC_B);
                        Adds(fPrev[k * VEC_B], fCur, 0.0f, VEC_B);
                        Adds(hLeft, hCur, 0.0f, VEC_B);
                        Adds(eVal, eCur, 0.0f, VEC_B);

                        // Update bestScore, bestI, bestJ on strict hCur > bestScore
                        Duplicate(curJ, static_cast<float>(j), VEC_B);
                        Compare(cmpMask, hCur, bestScore, CMPMODE::GT, VEC_B);
                        PipeBarrier<PIPE_V>();
                        Select(bestScore, cmpMask, hCur, bestScore, SELMODE::VSEL_TENSOR_TENSOR_MODE, VEC_B);
                        Select(bestI, cmpMask, curI, bestI, SELMODE::VSEL_TENSOR_TENSOR_MODE, VEC_B);
                        Select(bestJ, cmpMask, curJ, bestJ, SELMODE::VSEL_TENSOR_TENSOR_MODE, VEC_B);
                        PipeBarrier<PIPE_V>();
                    }
                }
            }

            Cast(outScore, bestScore, RoundMode::CAST_RINT, VEC_B);
            Cast(outI, bestI, RoundMode::CAST_RINT, VEC_B);
            Cast(outJ, bestJ, RoundMode::CAST_RINT, VEC_B);
            PipeBarrier<PIPE_ALL>();

            for (int32_t lane = 0; lane < nb; ++lane) {
                outPos.SetValue(lane * 2 + 0, outI.GetValue(lane));
                outPos.SetValue(lane * 2 + 1, outJ.GetValue(lane));
            }
            PipeBarrier<PIPE_ALL>();

            DataCopyExtParams sOutCp{1, static_cast<uint32_t>(nb * sizeof(int32_t)), 0, 0, 0};
            DataCopyExtParams pOutCp{1, static_cast<uint32_t>(nb * 2 * sizeof(int32_t)), 0, 0, 0};
            DataCopyPad(scoreGm[b0], outScore, sOutCp);
            DataCopyPad(posGm[b0 * 2], outPos, pOutCp);
            PipeBarrier<PIPE_ALL>();
        }
    }

private:
    TPipe pipe;
    TBuf<TPosition::VECCALC> hPrevBuf, fPrevBuf, qTransBuf, tTransBuf, rawRowBuf;
    TBuf<TPosition::VECCALC> eValBuf, hLeftBuf, eCurBuf, fCurBuf, hCurBuf, subBuf, t0Buf, t1Buf;
    TBuf<TPosition::VECCALC> matchBuf, mismatchBuf, bestScoreBuf, bestIBuf, bestJBuf, curIBuf, curJBuf, cmpMaskBuf;
    TBuf<TPosition::VECCALC> outScoreBuf, outIBuf, outJBuf, outPosBuf;
    GlobalTensor<uint8_t> qGm, tGm;
    GlobalTensor<int32_t> scoreGm, posGm;
    int32_t B, L, bandW;
    float fMatch, fMismatch, fGapOpen, fGapExt;
};

extern "C" __global__ __aicore__ void smith_waterman_banded_kernel(
    GM_ADDR query, GM_ADDR target, GM_ADDR max_score, GM_ADDR end_pos,
    int32_t B, int32_t L,
    int32_t match_score, int32_t mismatch_pen,
    int32_t gap_open, int32_t gap_ext, int32_t band_w) {
    SmithWatermanBandedKernel op;
    op.Init(query, target, max_score, end_pos, B, L, match_score, mismatch_pen, gap_open, gap_ext, band_w);
    op.Process();
}

void launch_smith_waterman_banded(
    uint32_t blockDim, void* stream,
    void* query, void* target, void* max_score, void* end_pos,
    int32_t B, int32_t L,
    int32_t match_score, int32_t mismatch_pen,
    int32_t gap_open, int32_t gap_ext, int32_t band_w) {
    smith_waterman_banded_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(query), reinterpret_cast<uint8_t*>(target),
        reinterpret_cast<uint8_t*>(max_score), reinterpret_cast<uint8_t*>(end_pos),
        B, L, match_score, mismatch_pen, gap_open, gap_ext, band_w);
}
KERNEL_EOF

cat << 'SOL_EOF' > solution.py
import torch
import torch_npu
import c2a_ext

def smith_waterman_banded(
    query: torch.Tensor,
    target: torch.Tensor,
    match_score: int = 2,
    mismatch_pen: int = -3,
    gap_open: int = -5,
    gap_ext: int = -1,
    band_w: int = 32,
) -> tuple[torch.Tensor, torch.Tensor]:
    return c2a_ext.smith_waterman_banded(
        query.contiguous(),
        target.contiguous(),
        int(match_score),
        int(mismatch_pen),
        int(gap_open),
        int(gap_ext),
        int(band_w),
    )
SOL_EOF

bash build.sh
