#!/usr/bin/env bash
set -euo pipefail
cd /workspace

cat << 'KERNEL_EOF' > csrc/kernel.cpp
#include "kernel_operator.h"
#include <cstdint>
#include <cmath>

using namespace AscendC;

// Deliberately simple, clean Ascend C Oracle baseline (2-pass tiled-H without
// persistent Q caching or double-buffered MTE2/V overlap). Leaves substantial
// optimization headroom for agents toward 910B3 HBM Roofline.
constexpr int32_t H_DIM = 7168;
constexpr int32_t TILE_H = 512;
constexpr int32_t NUM_TILES = H_DIM / TILE_H; // 14

class KimiK3AttnResOracle {
public:
    __aicore__ inline KimiK3AttnResOracle() {}
    __aicore__ inline void Init(
        GM_ADDR prefix, GM_ADDR delta, GM_ADDR blocks,
        GM_ADDR norm_w, GM_ADDR qk_w, GM_ADDR out_norm_w, GM_ADDR output,
        int64_t M, int64_t max_blocks, int64_t num_blocks, int64_t block_write_idx,
        int32_t has_delta, int32_t has_out_norm, float eps, float out_eps) {
        prefixGm.SetGlobalBuffer((__gm__ bfloat16_t*)prefix, M * H_DIM);
        deltaGm.SetGlobalBuffer((__gm__ bfloat16_t*)delta, M * H_DIM);
        blocksGm.SetGlobalBuffer((__gm__ bfloat16_t*)blocks, M * max_blocks * H_DIM);
        normWGm.SetGlobalBuffer((__gm__ bfloat16_t*)norm_w, H_DIM);
        qkWGm.SetGlobalBuffer((__gm__ bfloat16_t*)qk_w, H_DIM);
        outNormWGm.SetGlobalBuffer((__gm__ bfloat16_t*)out_norm_w, H_DIM);
        outputGm.SetGlobalBuffer((__gm__ bfloat16_t*)output, M * H_DIM);

        this->M = M;
        this->maxBlocks = max_blocks;
        this->numBlocks = num_blocks;
        this->writeIdx = block_write_idx;
        this->hasDelta = has_delta;
        this->hasOutNorm = has_out_norm;
        this->eps = eps;
        this->outEps = out_eps;

        pipe.InitBuffer(inBuf0, TILE_H * sizeof(bfloat16_t));
        pipe.InitBuffer(inBuf1, TILE_H * sizeof(bfloat16_t));
        pipe.InitBuffer(inBuf2, TILE_H * sizeof(bfloat16_t));
        pipe.InitBuffer(outBuf, TILE_H * sizeof(bfloat16_t));
        pipe.InitBuffer(f32Buf0, TILE_H * sizeof(float));
        pipe.InitBuffer(f32Buf1, TILE_H * sizeof(float));
        pipe.InitBuffer(f32Buf2, TILE_H * sizeof(float));
        pipe.InitBuffer(workBuf, TILE_H * sizeof(float));
        pipe.InitBuffer(yRowBuf, H_DIM * sizeof(float));
    }

    __aicore__ inline void Process() {
        int64_t coreIdx = GetBlockIdx();
        int64_t coreNum = GetBlockNum();
        int64_t N = numBlocks + 1;

        LocalTensor<bfloat16_t> b0 = inBuf0.Get<bfloat16_t>();
        LocalTensor<bfloat16_t> b1 = inBuf1.Get<bfloat16_t>();
        LocalTensor<bfloat16_t> b2 = inBuf2.Get<bfloat16_t>();
        LocalTensor<bfloat16_t> bout = outBuf.Get<bfloat16_t>();
        LocalTensor<float> f0 = f32Buf0.Get<float>();
        LocalTensor<float> f1 = f32Buf1.Get<float>();
        LocalTensor<float> f2 = f32Buf2.Get<float>();
        LocalTensor<float> work = workBuf.Get<float>();
        LocalTensor<float> yRow = yRowBuf.Get<float>();

        float logits[10];
        float alphas[10];

        for (int64_t m = coreIdx; m < M; m += coreNum) {
            // Pass 1: update prefix/block_write_idx if needed, compute logits[0..N-1]
            for (int64_t n = 0; n < N; ++n) {
                float sqSum = 0.0f;
                float dotSum = 0.0f;
                int64_t baseOff = (n < numBlocks)
                    ? ((m * maxBlocks + n) * H_DIM)
                    : (m * H_DIM);
                for (int32_t t = 0; t < NUM_TILES; ++t) {
                    int64_t off = t * TILE_H;
                    if (n < numBlocks) {
                        DataCopy(b0, blocksGm[baseOff + off], TILE_H);
                    } else {
                        DataCopy(b0, prefixGm[baseOff + off], TILE_H);
                    }
                    DataCopy(b1, normWGm[off], TILE_H);
                    DataCopy(b2, qkWGm[off], TILE_H);
                    PipeBarrier<PIPE_ALL>();

                    Cast(f0, b0, RoundMode::CAST_NONE, TILE_H);
                    if (n == numBlocks && (hasDelta || writeIdx >= 0)) {
                        if (hasDelta) {
                            DataCopy(bout, deltaGm[m * H_DIM + off], TILE_H);
                            PipeBarrier<PIPE_ALL>();
                            Cast(f1, bout, RoundMode::CAST_NONE, TILE_H);
                            PipeBarrier<PIPE_V>();
                            Add(f0, f0, f1, TILE_H);
                            PipeBarrier<PIPE_V>();
                            Cast(bout, f0, RoundMode::CAST_RINT, TILE_H);
                            PipeBarrier<PIPE_ALL>();
                            DataCopy(prefixGm[m * H_DIM + off], bout, TILE_H);
                            if (writeIdx >= 0) {
                                DataCopy(blocksGm[(m * maxBlocks + writeIdx) * H_DIM + off], bout, TILE_H);
                            }
                            PipeBarrier<PIPE_ALL>();
                            Cast(f0, bout, RoundMode::CAST_NONE, TILE_H);
                        } else if (writeIdx >= 0) {
                            DataCopy(blocksGm[(m * maxBlocks + writeIdx) * H_DIM + off], b0, TILE_H);
                            PipeBarrier<PIPE_ALL>();
                        }
                    }

                    Cast(f1, b1, RoundMode::CAST_NONE, TILE_H);
                    Cast(f2, b2, RoundMode::CAST_NONE, TILE_H);
                    PipeBarrier<PIPE_V>();
                    Mul(f1, f1, f2, TILE_H); // Q = norm_w * qk_w
                    PipeBarrier<PIPE_V>();
                    Mul(f2, f0, f1, TILE_H); // v * Q
                    PipeBarrier<PIPE_V>();
                    Mul(f1, f0, f0, TILE_H); // v * v
                    PipeBarrier<PIPE_V>();
                    ReduceSum<float>(f0, f1, work, TILE_H);
                    PipeBarrier<PIPE_ALL>();
                    sqSum += f0.GetValue(0);
                    PipeBarrier<PIPE_V>();
                    ReduceSum<float>(f1, f2, work, TILE_H);
                    PipeBarrier<PIPE_ALL>();
                    dotSum += f1.GetValue(0);
                    PipeBarrier<PIPE_ALL>();
                }
                float meanSq = sqSum / static_cast<float>(H_DIM) + eps;
                Duplicate(f0, meanSq, 8);
                PipeBarrier<PIPE_V>();
                Rsqrt(f1, f0, 8);
                PipeBarrier<PIPE_ALL>();
                float rsig = f1.GetValue(0);
                rsig = rsig * (1.5f - 0.5f * meanSq * rsig * rsig);
                logits[n] = dotSum * rsig;
            }

            // Softmax across N sources using AscendC::Exp on UB tensor
            float maxL = logits[0];
            for (int64_t n = 1; n < N; ++n) {
                if (logits[n] > maxL) maxL = logits[n];
            }
            for (int64_t n = 0; n < N; ++n) {
                f0.SetValue(n, logits[n] - maxL);
            }
            for (int64_t n = N; n < 16; ++n) {
                f0.SetValue(n, 0.0f);
            }
            PipeBarrier<PIPE_ALL>();
            Exp(f1, f0, 16);
            PipeBarrier<PIPE_ALL>();
            float sumExp = 0.0f;
            for (int64_t n = 0; n < N; ++n) {
                alphas[n] = f1.GetValue(n);
                sumExp += alphas[n];
            }
            float invSum = 1.0f / sumExp;
            for (int64_t n = 0; n < N; ++n) {
                alphas[n] *= invSum;
            }

            // Pass 2: accumulate yRow[0..H_DIM-1] in UB
            Duplicate(yRow, 0.0f, H_DIM);
            PipeBarrier<PIPE_V>();
            for (int64_t n = 0; n < N; ++n) {
                float a = alphas[n];
                int64_t baseOff = (n < numBlocks)
                    ? ((m * maxBlocks + n) * H_DIM)
                    : (m * H_DIM);
                for (int32_t t = 0; t < NUM_TILES; ++t) {
                    int64_t off = t * TILE_H;
                    if (n < numBlocks) {
                        DataCopy(b0, blocksGm[baseOff + off], TILE_H);
                    } else {
                        DataCopy(b0, prefixGm[baseOff + off], TILE_H);
                    }
                    PipeBarrier<PIPE_ALL>();
                    Cast(f0, b0, RoundMode::CAST_NONE, TILE_H);
                    PipeBarrier<PIPE_V>();
                    Axpy(yRow[off], f0, a, TILE_H);
                    PipeBarrier<PIPE_ALL>();
                }
            }

            // Optional output RMSNorm + store output[m, :]
            if (hasOutNorm) {
                float ySq = 0.0f;
                for (int32_t t = 0; t < NUM_TILES; ++t) {
                    int64_t off = t * TILE_H;
                    Mul(f1, yRow[off], yRow[off], TILE_H);
                    PipeBarrier<PIPE_V>();
                    ReduceSum<float>(f0, f1, work, TILE_H);
                    PipeBarrier<PIPE_ALL>();
                    ySq += f0.GetValue(0);
                    PipeBarrier<PIPE_ALL>();
                }
                float yMeanSq = ySq / static_cast<float>(H_DIM) + outEps;
                Duplicate(f0, yMeanSq, 8);
                PipeBarrier<PIPE_V>();
                Rsqrt(f1, f0, 8);
                PipeBarrier<PIPE_ALL>();
                float yRsig = f1.GetValue(0);
                yRsig = yRsig * (1.5f - 0.5f * yMeanSq * yRsig * yRsig);
                for (int32_t t = 0; t < NUM_TILES; ++t) {
                    int64_t off = t * TILE_H;
                    DataCopy(b1, outNormWGm[off], TILE_H);
                    PipeBarrier<PIPE_ALL>();
                    Cast(f1, b1, RoundMode::CAST_NONE, TILE_H);
                    PipeBarrier<PIPE_V>();
                    Muls(f0, yRow[off], yRsig, TILE_H);
                    PipeBarrier<PIPE_V>();
                    Mul(f0, f0, f1, TILE_H);
                    PipeBarrier<PIPE_V>();
                    Cast(bout, f0, RoundMode::CAST_RINT, TILE_H);
                    PipeBarrier<PIPE_ALL>();
                    DataCopy(outputGm[m * H_DIM + off], bout, TILE_H);
                    PipeBarrier<PIPE_ALL>();
                }
            } else {
                for (int32_t t = 0; t < NUM_TILES; ++t) {
                    int64_t off = t * TILE_H;
                    Cast(bout, yRow[off], RoundMode::CAST_RINT, TILE_H);
                    PipeBarrier<PIPE_ALL>();
                    DataCopy(outputGm[m * H_DIM + off], bout, TILE_H);
                    PipeBarrier<PIPE_ALL>();
                }
            }
        }
    }

private:
    TPipe pipe;
    TBuf<TPosition::VECCALC> inBuf0, inBuf1, inBuf2, outBuf;
    TBuf<TPosition::VECCALC> f32Buf0, f32Buf1, f32Buf2, workBuf, yRowBuf;
    GlobalTensor<bfloat16_t> prefixGm, deltaGm, blocksGm, normWGm, qkWGm, outNormWGm, outputGm;
    int64_t M, maxBlocks, numBlocks, writeIdx;
    int32_t hasDelta, hasOutNorm;
    float eps, outEps;
};

extern "C" __global__ __aicore__ void kimi_k3_attn_res_kernel(
    GM_ADDR prefix, GM_ADDR delta, GM_ADDR blocks,
    GM_ADDR norm_w, GM_ADDR qk_w, GM_ADDR out_norm_w, GM_ADDR output,
    int64_t M, int64_t max_blocks, int64_t num_blocks, int64_t block_write_idx,
    int32_t has_delta, int32_t has_out_norm, float eps, float out_eps) {
    KimiK3AttnResOracle op;
    op.Init(prefix, delta, blocks, norm_w, qk_w, out_norm_w, output,
            M, max_blocks, num_blocks, block_write_idx, has_delta, has_out_norm, eps, out_eps);
    op.Process();
}

void launch_kimi_k3_attn_res(
    uint32_t blockDim, void* stream,
    void* prefix, void* delta, void* blocks,
    void* norm_w, void* qk_w, void* out_norm_w, void* output,
    int64_t M, int64_t max_blocks, int64_t num_blocks, int64_t block_write_idx,
    int32_t has_delta, int32_t has_out_norm, float eps, float out_eps) {
    kimi_k3_attn_res_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(prefix), reinterpret_cast<uint8_t*>(delta),
        reinterpret_cast<uint8_t*>(blocks), reinterpret_cast<uint8_t*>(norm_w),
        reinterpret_cast<uint8_t*>(qk_w), reinterpret_cast<uint8_t*>(out_norm_w),
        reinterpret_cast<uint8_t*>(output),
        M, max_blocks, num_blocks, block_write_idx,
        has_delta, has_out_norm, eps, out_eps);
}
KERNEL_EOF

cat << 'SOL_EOF' > solution.py
import torch
import torch_npu
import c2a_ext

def kimi_k3_attn_res(
    prefix: torch.Tensor,
    delta: torch.Tensor | None,
    blocks: torch.Tensor,
    norm_weight: torch.Tensor,
    qk_weight: torch.Tensor,
    output_norm_weight: torch.Tensor | None,
    output: torch.Tensor,
    num_blocks: int,
    block_write_idx: int = -1,
    eps: float = 1e-6,
    output_norm_eps: float = 1e-6,
) -> None:
    if prefix.size(0) == 0:
        return
    c2a_ext.kimi_k3_attn_res(
        prefix, delta, blocks, norm_weight, qk_weight, output_norm_weight,
        output, int(num_blocks), int(block_write_idx), float(eps), float(output_norm_eps),
    )
SOL_EOF

bash build.sh
python3 dev_bench.py
