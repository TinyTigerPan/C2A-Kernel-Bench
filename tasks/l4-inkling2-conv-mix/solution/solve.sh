#!/usr/bin/env bash
set -euo pipefail
cd /workspace

cat << 'KERNEL_EOF' > csrc/kernel.cpp
#include "kernel_operator.h"
#include <cstdint>

using namespace AscendC;

// Clean 2-pass tiled Ascend C Oracle baseline for Inkling2 Conv+Mix+RMSNorm.
// Keeps full yRow and mixRow in UB (36 KB total) and tiles D in 256-wide chunks.
// Leaves large optimization headroom (1-pass BF16 stack caching, persistent weight/query
// residency across tokens, vectorized tap unpacking, double-buffered MTE2/V/MTE3).
constexpr int32_t MAX_D = 4608;
constexpr int32_t TILE_D = 256;

class Inkling2ConvMixOracle {
public:
    __aicore__ inline Inkling2ConvMixOracle() {}

    __aicore__ inline void Init(
        GM_ADDR x, GM_ADDR cache, GM_ADDR conv_weight,
        GM_ADDR positions, GM_ADDR seq_idx, GM_ADDR slots,
        GM_ADDR block_table, GM_ADDR query_start,
        GM_ADDR residual, GM_ADDR addend, GM_ADDR conv_out,
        GM_ADDR stack, GM_ADDR last, GM_ADDR queries, GM_ADDR norm_weight, GM_ADDR out,
        int64_t T, int64_t D, int64_t N_stack, int64_t Q,
        int64_t num_blocks, int64_t num_heads, int64_t block_size, int64_t head_dim,
        int64_t num_reqs, int64_t max_blocks,
        int64_t stream_offset, int64_t stream_width,
        int32_t has_res, int32_t has_add, int32_t has_last, int32_t has_norm,
        float conv_scale, float eps, float norm_eps) {
        this->T = T;
        this->D = D;
        this->NStack = N_stack;
        this->Q = Q;
        this->numHeads = num_heads;
        this->blockSize = block_size;
        this->headDim = head_dim;
        this->maxBlocks = max_blocks;
        this->streamOffset = stream_offset;
        this->streamWidth = stream_width;
        this->hasRes = has_res;
        this->hasAdd = has_add;
        this->hasLast = has_last;
        this->hasNorm = has_norm;
        this->convScale = conv_scale;
        this->eps = eps;
        this->normEps = norm_eps;

        this->cacheSlotStride = head_dim;
        this->cacheHeadStride = block_size * head_dim;
        this->cacheBlockStride = num_heads * this->cacheHeadStride;

        xGm.SetGlobalBuffer((__gm__ bfloat16_t*)x, T * D);
        cacheGm.SetGlobalBuffer((__gm__ bfloat16_t*)cache, num_blocks * this->cacheBlockStride);
        cwGm.SetGlobalBuffer((__gm__ bfloat16_t*)conv_weight, D * 4);
        posGm.SetGlobalBuffer((__gm__ int64_t*)positions, T);
        seqGm.SetGlobalBuffer((__gm__ int32_t*)seq_idx, T);
        slotGm.SetGlobalBuffer((__gm__ int64_t*)slots, T);
        btGm.SetGlobalBuffer((__gm__ int32_t*)block_table, num_reqs * max_blocks);
        qsGm.SetGlobalBuffer((__gm__ int32_t*)query_start, T);
        resGm.SetGlobalBuffer((__gm__ bfloat16_t*)residual, T * D);
        addGm.SetGlobalBuffer((__gm__ bfloat16_t*)addend, T * D);
        coGm.SetGlobalBuffer((__gm__ bfloat16_t*)conv_out, T * D);
        stkGm.SetGlobalBuffer((__gm__ bfloat16_t*)stack, N_stack * T * D);
        lastGm.SetGlobalBuffer((__gm__ bfloat16_t*)last, T * D);
        qGm.SetGlobalBuffer((__gm__ float*)queries, Q * D);
        nwGm.SetGlobalBuffer((__gm__ bfloat16_t*)norm_weight, Q * D);
        if (has_norm) {
            outBfGm.SetGlobalBuffer((__gm__ bfloat16_t*)out, Q * T * D);
        } else {
            outF32Gm.SetGlobalBuffer((__gm__ float*)out, Q * T * D);
        }

        pipe.InitBuffer(yRowBuf, MAX_D * sizeof(float));
        pipe.InitBuffer(mixRowBuf, MAX_D * sizeof(float));
        pipe.InitBuffer(bf0Buf, TILE_D * sizeof(bfloat16_t));
        pipe.InitBuffer(bf1Buf, TILE_D * sizeof(bfloat16_t));
        pipe.InitBuffer(cacheTmpBuf, TILE_D * sizeof(bfloat16_t));
        pipe.InitBuffer(cwBfBuf, TILE_D * 4 * sizeof(bfloat16_t));
        pipe.InitBuffer(cwFBuf, TILE_D * 4 * sizeof(float));
        pipe.InitBuffer(f0Buf, TILE_D * sizeof(float));
        pipe.InitBuffer(f1Buf, TILE_D * sizeof(float));
        pipe.InitBuffer(f2Buf, TILE_D * sizeof(float));
        pipe.InitBuffer(wTapBuf, 4 * TILE_D * sizeof(float));
        pipe.InitBuffer(workBuf, TILE_D * sizeof(float));
        pipe.InitBuffer(redBuf, 16 * sizeof(float));
        pipe.InitBuffer(i64Buf, 8 * sizeof(int64_t));
        pipe.InitBuffer(i32Buf, 8 * sizeof(int32_t));
    }

    __aicore__ inline void LoadCacheTile(LocalTensor<bfloat16_t>& dst, int64_t blk, int64_t off, int64_t cOff) {
        int64_t base = blk * cacheBlockStride + off * cacheSlotStride;
        LocalTensor<bfloat16_t> tmp = cacheTmpBuf.Get<bfloat16_t>();
        DataCopyPadExtParams<bfloat16_t> padBf{};
        for (int64_t s = 0; s < TILE_D; ) {
            int64_t c = cOff + s;
            int64_t h = c / streamWidth;
            if (h >= numHeads) h = numHeads - 1;
            int64_t inHead = c % streamWidth;
            int64_t remTile = TILE_D - s;
            int64_t remHead = streamWidth - inHead;
            int64_t cur = remTile < remHead ? remTile : remHead;
            int64_t copyLen = cur < streamWidth ? cur : streamWidth;
            int64_t col = streamOffset + inHead;
            DataCopyExtParams cp{1, static_cast<uint32_t>(copyLen * sizeof(bfloat16_t)), 0, 0, 0};
            if ((s & 15) == 0) {
                DataCopyPad(dst[s], cacheGm[base + h * cacheHeadStride + col], cp, padBf);
            } else {
                DataCopyPad(tmp, cacheGm[base + h * cacheHeadStride + col], cp, padBf);
                PipeBarrier<PIPE_ALL>();
                for (int64_t i = 0; i < copyLen; ++i) {
                    dst.SetValue(s + i, tmp.GetValue(i));
                }
                PipeBarrier<PIPE_ALL>();
            }
            s += copyLen;
        }
    }

    __aicore__ inline void StoreCacheTile(LocalTensor<bfloat16_t>& src, int64_t blk, int64_t off, int64_t cOff) {
        int64_t base = blk * cacheBlockStride + off * cacheSlotStride;
        LocalTensor<bfloat16_t> tmp = cacheTmpBuf.Get<bfloat16_t>();
        for (int64_t s = 0; s < TILE_D; ) {
            int64_t c = cOff + s;
            int64_t h = c / streamWidth;
            if (h >= numHeads) h = numHeads - 1;
            int64_t inHead = c % streamWidth;
            int64_t remTile = TILE_D - s;
            int64_t remHead = streamWidth - inHead;
            int64_t cur = remTile < remHead ? remTile : remHead;
            int64_t copyLen = cur < streamWidth ? cur : streamWidth;
            int64_t col = streamOffset + inHead;
            DataCopyExtParams cp{1, static_cast<uint32_t>(copyLen * sizeof(bfloat16_t)), 0, 0, 0};
            if ((s & 15) == 0) {
                DataCopyPad(cacheGm[base + h * cacheHeadStride + col], src[s], cp);
            } else {
                for (int64_t i = 0; i < copyLen; ++i) {
                    tmp.SetValue(i, src.GetValue(s + i));
                }
                PipeBarrier<PIPE_ALL>();
                DataCopyPad(cacheGm[base + h * cacheHeadStride + col], tmp, cp);
                PipeBarrier<PIPE_ALL>();
            }
            s += copyLen;
        }
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline float RsqrtNr(float val, LocalTensor<float>& tmp, LocalTensor<float>& red) {
        Duplicate(tmp, val, 8);
        PipeBarrier<PIPE_V>();
        Rsqrt(red, tmp, 8);
        PipeBarrier<PIPE_ALL>();
        float r = red.GetValue(0);
        return r * (1.5f - 0.5f * val * r * r);
    }

    __aicore__ inline void Process() {
        int64_t coreIdx = GetBlockIdx();
        int64_t coreNum = GetBlockNum();
        int64_t numTiles = D / TILE_D;
        int64_t K = NStack + 1;

        LocalTensor<float> yRow = yRowBuf.Get<float>();
        LocalTensor<float> mixRow = mixRowBuf.Get<float>();
        LocalTensor<bfloat16_t> bf0 = bf0Buf.Get<bfloat16_t>();
        LocalTensor<bfloat16_t> bf1 = bf1Buf.Get<bfloat16_t>();
        LocalTensor<bfloat16_t> cwBf = cwBfBuf.Get<bfloat16_t>();
        LocalTensor<float> cwF = cwFBuf.Get<float>();
        LocalTensor<float> f0 = f0Buf.Get<float>();
        LocalTensor<float> f1 = f1Buf.Get<float>();
        LocalTensor<float> f2 = f2Buf.Get<float>();
        LocalTensor<float> wTap = wTapBuf.Get<float>();
        LocalTensor<float> work = workBuf.Get<float>();
        LocalTensor<float> red = redBuf.Get<float>();
        LocalTensor<int64_t> i64T = i64Buf.Get<int64_t>();
        LocalTensor<int32_t> i32T = i32Buf.Get<int32_t>();

        DataCopyExtParams cp8{1, 8, 0, 0, 0};
        DataCopyExtParams cp4{1, 4, 0, 0, 0};
        DataCopyPadExtParams<int64_t> pp64{false, 0, 0, 0};
        DataCopyPadExtParams<int32_t> pp32{false, 0, 0, 0};

        float invRms[10];
        float logits[3][10];
        float alphas[10];

        for (int64_t t = coreIdx; t < T; t += coreNum) {
            // Load token metadata via DataCopyPad
            DataCopyPad(i64T, posGm[t], cp8, pp64);
            PipeBarrier<PIPE_ALL>();
            int64_t pos = i64T.GetValue(0);

            DataCopyPad(i64T, slotGm[t], cp8, pp64);
            PipeBarrier<PIPE_ALL>();
            int64_t slot = i64T.GetValue(0);

            DataCopyPad(i32T, qsGm[t], cp4, pp32);
            PipeBarrier<PIPE_ALL>();
            int64_t qstart = static_cast<int64_t>(i32T.GetValue(0));

            DataCopyPad(i32T, seqGm[t], cp4, pp32);
            PipeBarrier<PIPE_ALL>();
            int64_t req = static_cast<int64_t>(i32T.GetValue(0));

            bool valid = (slot >= 0);
            int64_t writeBlk = valid ? (slot / blockSize) : 0;
            int64_t writeOff = valid ? (slot % blockSize) : 0;

            int32_t tapMode[3];
            int64_t tapBlk[3];
            int64_t tapOff[3];
            for (int32_t k = 0; k < 3; ++k) {
                int64_t lag = 3 - k;
                if (valid && pos >= lag) {
                    if (t - lag >= qstart) {
                        tapMode[k] = 1;
                        tapBlk[k] = 0;
                        tapOff[k] = 0;
                    } else {
                        tapMode[k] = 2;
                        int64_t srcPos = pos - lag;
                        int64_t blkI = srcPos / blockSize;
                        if (blkI >= maxBlocks) blkI = maxBlocks - 1;
                        DataCopyPad(i32T, btGm[req * maxBlocks + blkI], cp4, pp32);
                        PipeBarrier<PIPE_ALL>();
                        tapBlk[k] = static_cast<int64_t>(i32T.GetValue(0));
                        tapOff[k] = srcPos % blockSize;
                    }
                } else {
                    tapMode[k] = 0;
                    tapBlk[k] = 0;
                    tapOff[k] = 0;
                }
            }

            // Stage 1 + 2: Paged Short Conv1D + Cache Write + Residual/Addend + conv_out + last -> yRow
            for (int64_t ti = 0; ti < numTiles; ++ti) {
                int64_t cOff = ti * TILE_D;
                DataCopy(bf0, xGm[t * D + cOff], TILE_D);
                DataCopy(cwBf, cwGm[cOff * 4], TILE_D * 4);
                PipeBarrier<PIPE_ALL>();

                if (valid) {
                    StoreCacheTile(bf0, writeBlk, writeOff, cOff);
                }
                Cast(cwF, cwBf, RoundMode::CAST_NONE, TILE_D * 4);
                PipeBarrier<PIPE_ALL>();
                for (int32_t i = 0; i < TILE_D; ++i) {
                    wTap.SetValue(0 * TILE_D + i, cwF.GetValue(4 * i + 0));
                    wTap.SetValue(1 * TILE_D + i, cwF.GetValue(4 * i + 1));
                    wTap.SetValue(2 * TILE_D + i, cwF.GetValue(4 * i + 2));
                    wTap.SetValue(3 * TILE_D + i, cwF.GetValue(4 * i + 3));
                }
                PipeBarrier<PIPE_ALL>();

                Duplicate(f0, 0.0f, TILE_D);
                PipeBarrier<PIPE_V>();

                for (int32_t k = 0; k < 3; ++k) {
                    if (tapMode[k] == 0) continue;
                    if (tapMode[k] == 1) {
                        int64_t lag = 3 - k;
                        DataCopy(bf1, xGm[(t - lag) * D + cOff], TILE_D);
                    } else {
                        LoadCacheTile(bf1, tapBlk[k], tapOff[k], cOff);
                    }
                    PipeBarrier<PIPE_ALL>();
                    Cast(f1, bf1, RoundMode::CAST_NONE, TILE_D);
                    PipeBarrier<PIPE_V>();
                    Mul(f1, f1, wTap[k * TILE_D], TILE_D);
                    PipeBarrier<PIPE_V>();
                    Add(f0, f0, f1, TILE_D);
                    PipeBarrier<PIPE_V>();
                }

                // Current x[t]
                Cast(f1, bf0, RoundMode::CAST_NONE, TILE_D);
                PipeBarrier<PIPE_V>();
                if (valid && pos >= 0) {
                    Mul(f2, f1, wTap[3 * TILE_D], TILE_D);
                    PipeBarrier<PIPE_V>();
                    Add(f0, f0, f2, TILE_D);
                    PipeBarrier<PIPE_V>();
                }
                Add(f0, f0, f1, TILE_D);
                PipeBarrier<PIPE_V>();
                Muls(f0, f0, convScale, TILE_D);
                PipeBarrier<PIPE_V>();
                Cast(bf1, f0, RoundMode::CAST_RINT, TILE_D);
                PipeBarrier<PIPE_V>();
                Cast(f0, bf1, RoundMode::CAST_NONE, TILE_D);
                PipeBarrier<PIPE_ALL>();

                if (hasAdd) {
                    DataCopy(bf0, addGm[t * D + cOff], TILE_D);
                    PipeBarrier<PIPE_ALL>();
                    Cast(f2, bf0, RoundMode::CAST_NONE, TILE_D);
                    PipeBarrier<PIPE_V>();
                    if (hasRes) {
                        DataCopy(bf0, resGm[t * D + cOff], TILE_D);
                        PipeBarrier<PIPE_ALL>();
                        Cast(f1, bf0, RoundMode::CAST_NONE, TILE_D);
                        PipeBarrier<PIPE_V>();
                        Add(f2, f1, f2, TILE_D);
                        PipeBarrier<PIPE_V>();
                    }
                    Add(f0, f2, f0, TILE_D);
                    PipeBarrier<PIPE_V>();
                    Cast(bf1, f0, RoundMode::CAST_RINT, TILE_D);
                    PipeBarrier<PIPE_V>();
                    Cast(f0, bf1, RoundMode::CAST_NONE, TILE_D);
                    PipeBarrier<PIPE_ALL>();
                }

                DataCopy(coGm[t * D + cOff], bf1, TILE_D);
                PipeBarrier<PIPE_ALL>();

                if (hasLast) {
                    DataCopy(bf0, lastGm[t * D + cOff], TILE_D);
                    PipeBarrier<PIPE_ALL>();
                    Cast(f2, bf0, RoundMode::CAST_NONE, TILE_D);
                    PipeBarrier<PIPE_V>();
                    Add(f0, f2, f0, TILE_D);
                    PipeBarrier<PIPE_V>();
                }
                Adds(yRow[cOff], f0, 0.0f, TILE_D);
                PipeBarrier<PIPE_ALL>();
            }

            // Stage 3: Source statistics (inv_rms[n] and logits[q][n])
            for (int64_t n = 0; n < K; ++n) {
                float sqSum = 0.0f;
                float dotQ[3] = {0.0f, 0.0f, 0.0f};
                for (int64_t ti = 0; ti < numTiles; ++ti) {
                    int64_t cOff = ti * TILE_D;
                    if (n < NStack) {
                        DataCopy(bf0, stkGm[(n * T + t) * D + cOff], TILE_D);
                        PipeBarrier<PIPE_ALL>();
                        Cast(f0, bf0, RoundMode::CAST_NONE, TILE_D);
                        PipeBarrier<PIPE_V>();
                    } else {
                        Adds(f0, yRow[cOff], 0.0f, TILE_D);
                        PipeBarrier<PIPE_V>();
                    }
                    Mul(f1, f0, f0, TILE_D);
                    PipeBarrier<PIPE_V>();
                    ReduceSum<float>(red, f1, work, TILE_D);
                    PipeBarrier<PIPE_ALL>();
                    sqSum += red.GetValue(0);
                    PipeBarrier<PIPE_ALL>();

                    for (int64_t q = 0; q < Q; ++q) {
                        DataCopy(f2, qGm[q * D + cOff], TILE_D);
                        PipeBarrier<PIPE_ALL>();
                        Mul(f1, f0, f2, TILE_D);
                        PipeBarrier<PIPE_V>();
                        ReduceSum<float>(red, f1, work, TILE_D);
                        PipeBarrier<PIPE_ALL>();
                        dotQ[q] += red.GetValue(0);
                        PipeBarrier<PIPE_ALL>();
                    }
                }
                invRms[n] = RsqrtNr(sqSum / static_cast<float>(D) + eps, f1, red);
                for (int64_t q = 0; q < Q; ++q) {
                    logits[q][n] = dotQ[q] * invRms[n];
                }
            }

            // Stage 4: Per-query softmax + RMS-normalized mix + optional output RMSNorm + store
            for (int64_t q = 0; q < Q; ++q) {
                float maxL = logits[q][0];
                for (int64_t n = 1; n < K; ++n) {
                    if (logits[q][n] > maxL) maxL = logits[q][n];
                }
                for (int64_t n = 0; n < K; ++n) {
                    f0.SetValue(n, logits[q][n] - maxL);
                }
                for (int64_t n = K; n < 16; ++n) {
                    f0.SetValue(n, 0.0f);
                }
                PipeBarrier<PIPE_ALL>();
                Exp(f1, f0, 16);
                PipeBarrier<PIPE_ALL>();
                float sumExp = 0.0f;
                for (int64_t n = 0; n < K; ++n) {
                    alphas[n] = f1.GetValue(n);
                    sumExp += alphas[n];
                }
                float invSum = 1.0f / sumExp;
                for (int64_t n = 0; n < K; ++n) {
                    alphas[n] = (alphas[n] * invSum) * invRms[n];
                }

                Duplicate(mixRow, 0.0f, D);
                PipeBarrier<PIPE_V>();
                for (int64_t n = 0; n < K; ++n) {
                    float w = alphas[n];
                    if (n < NStack) {
                        for (int64_t ti = 0; ti < numTiles; ++ti) {
                            int64_t cOff = ti * TILE_D;
                            DataCopy(bf0, stkGm[(n * T + t) * D + cOff], TILE_D);
                            PipeBarrier<PIPE_ALL>();
                            Cast(f0, bf0, RoundMode::CAST_NONE, TILE_D);
                            PipeBarrier<PIPE_V>();
                            Axpy(mixRow[cOff], f0, w, TILE_D);
                            PipeBarrier<PIPE_ALL>();
                        }
                    } else {
                        Axpy(mixRow, yRow, w, D);
                        PipeBarrier<PIPE_V>();
                    }
                }

                if (hasNorm) {
                    float mSq = 0.0f;
                    for (int64_t ti = 0; ti < numTiles; ++ti) {
                        int64_t cOff = ti * TILE_D;
                        Mul(f1, mixRow[cOff], mixRow[cOff], TILE_D);
                        PipeBarrier<PIPE_V>();
                        ReduceSum<float>(red, f1, work, TILE_D);
                        PipeBarrier<PIPE_ALL>();
                        mSq += red.GetValue(0);
                        PipeBarrier<PIPE_ALL>();
                    }
                    float rstd = RsqrtNr(mSq / static_cast<float>(D) + normEps, f1, red);
                    for (int64_t ti = 0; ti < numTiles; ++ti) {
                        int64_t cOff = ti * TILE_D;
                        DataCopy(bf1, nwGm[q * D + cOff], TILE_D);
                        PipeBarrier<PIPE_ALL>();
                        Cast(f1, bf1, RoundMode::CAST_NONE, TILE_D);
                        PipeBarrier<PIPE_V>();
                        Muls(f0, mixRow[cOff], rstd, TILE_D);
                        PipeBarrier<PIPE_V>();
                        Mul(f0, f0, f1, TILE_D);
                        PipeBarrier<PIPE_V>();
                        Cast(bf0, f0, RoundMode::CAST_RINT, TILE_D);
                        PipeBarrier<PIPE_ALL>();
                        DataCopy(outBfGm[(q * T + t) * D + cOff], bf0, TILE_D);
                        PipeBarrier<PIPE_ALL>();
                    }
                } else {
                    for (int64_t ti = 0; ti < numTiles; ++ti) {
                        int64_t cOff = ti * TILE_D;
                        DataCopy(outF32Gm[(q * T + t) * D + cOff], mixRow[cOff], TILE_D);
                        PipeBarrier<PIPE_ALL>();
                    }
                }
            }
        }
    }

private:
    TPipe pipe;
    TBuf<TPosition::VECCALC> yRowBuf, mixRowBuf;
    TBuf<TPosition::VECCALC> bf0Buf, bf1Buf, cacheTmpBuf, cwBfBuf, cwFBuf;
    TBuf<TPosition::VECCALC> f0Buf, f1Buf, f2Buf, wTapBuf, workBuf, redBuf, i64Buf, i32Buf;
    GlobalTensor<bfloat16_t> xGm, cacheGm, cwGm, resGm, addGm, coGm, stkGm, lastGm, nwGm, outBfGm;
    GlobalTensor<float> qGm, outF32Gm;
    GlobalTensor<int64_t> posGm, slotGm;
    GlobalTensor<int32_t> seqGm, btGm, qsGm;
    int64_t T, D, NStack, Q, numHeads, blockSize, headDim, maxBlocks, streamOffset, streamWidth;
    int64_t cacheSlotStride, cacheHeadStride, cacheBlockStride;
    int32_t hasRes, hasAdd, hasLast, hasNorm;
    float convScale, eps, normEps;
};

extern "C" __global__ __aicore__ void inkling2_conv_mix_kernel(
    GM_ADDR x, GM_ADDR cache, GM_ADDR conv_weight,
    GM_ADDR positions, GM_ADDR seq_idx, GM_ADDR slots,
    GM_ADDR block_table, GM_ADDR query_start,
    GM_ADDR residual, GM_ADDR addend, GM_ADDR conv_out,
    GM_ADDR stack, GM_ADDR last, GM_ADDR queries, GM_ADDR norm_weight, GM_ADDR out,
    int64_t T, int64_t D, int64_t N_stack, int64_t Q,
    int64_t num_blocks, int64_t num_heads, int64_t block_size, int64_t head_dim,
    int64_t num_reqs, int64_t max_blocks,
    int64_t stream_offset, int64_t stream_width,
    int32_t has_res, int32_t has_add, int32_t has_last, int32_t has_norm,
    float conv_scale, float eps, float norm_eps) {
    Inkling2ConvMixOracle op;
    op.Init(x, cache, conv_weight, positions, seq_idx, slots, block_table, query_start,
            residual, addend, conv_out, stack, last, queries, norm_weight, out,
            T, D, N_stack, Q, num_blocks, num_heads, block_size, head_dim,
            num_reqs, max_blocks, stream_offset, stream_width,
            has_res, has_add, has_last, has_norm, conv_scale, eps, norm_eps);
    op.Process();
}

void launch_inkling2_conv_mix(
    uint32_t blockDim, void* stream,
    void* x, void* cache, void* conv_weight,
    void* positions, void* seq_idx, void* slots,
    void* block_table, void* query_start,
    void* residual, void* addend, void* conv_out,
    void* stack, void* last, void* queries, void* norm_weight, void* out,
    int64_t T, int64_t D, int64_t N_stack, int64_t Q,
    int64_t num_blocks, int64_t num_heads, int64_t block_size, int64_t head_dim,
    int64_t num_reqs, int64_t max_blocks,
    int64_t stream_offset, int64_t stream_width,
    int32_t has_res, int32_t has_add, int32_t has_last, int32_t has_norm,
    float conv_scale, float eps, float norm_eps) {
    inkling2_conv_mix_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(x), reinterpret_cast<uint8_t*>(cache),
        reinterpret_cast<uint8_t*>(conv_weight), reinterpret_cast<uint8_t*>(positions),
        reinterpret_cast<uint8_t*>(seq_idx), reinterpret_cast<uint8_t*>(slots),
        reinterpret_cast<uint8_t*>(block_table), reinterpret_cast<uint8_t*>(query_start),
        reinterpret_cast<uint8_t*>(residual), reinterpret_cast<uint8_t*>(addend),
        reinterpret_cast<uint8_t*>(conv_out), reinterpret_cast<uint8_t*>(stack),
        reinterpret_cast<uint8_t*>(last), reinterpret_cast<uint8_t*>(queries),
        reinterpret_cast<uint8_t*>(norm_weight), reinterpret_cast<uint8_t*>(out),
        T, D, N_stack, Q, num_blocks, num_heads, block_size, head_dim,
        num_reqs, max_blocks, stream_offset, stream_width,
        has_res, has_add, has_last, has_norm, conv_scale, eps, norm_eps);
}
KERNEL_EOF

cat << 'SOL_EOF' > solution.py
import torch
import torch_npu
import c2a_ext

def inkling2_conv_mix(
    x: torch.Tensor,
    cache: torch.Tensor,
    conv_weight: torch.Tensor,
    positions: torch.Tensor,
    seq_idx: torch.Tensor,
    slots: torch.Tensor,
    block_table: torch.Tensor,
    query_start: torch.Tensor,
    stream_offset: int,
    stream_width: int,
    conv_scale: float,
    residual: torch.Tensor | None,
    addend: torch.Tensor | None,
    conv_out: torch.Tensor,
    stack: torch.Tensor,
    last: torch.Tensor | None,
    queries: torch.Tensor,
    norm_weight: torch.Tensor | None,
    eps: float,
    norm_eps: float,
    out: torch.Tensor,
) -> None:
    if x.size(0) == 0:
        return
    c2a_ext.inkling2_conv_mix(
        x, cache, conv_weight, positions, seq_idx, slots, block_table, query_start,
        int(stream_offset), int(stream_width), float(conv_scale),
        residual, addend, conv_out, stack, last, queries, norm_weight,
        float(eps), float(norm_eps), out,
    )
SOL_EOF

bash build.sh
python3 dev_bench.py
