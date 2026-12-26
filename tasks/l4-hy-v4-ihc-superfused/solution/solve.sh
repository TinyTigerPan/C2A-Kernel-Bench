#!/usr/bin/env bash
set -euo pipefail
cd /workspace

cat << 'KERNEL_EOF' > csrc/kernel.cpp
#include "kernel_operator.h"
#include <cstdint>

using namespace AscendC;

constexpr int32_t MAX_H = 6144;
constexpr int32_t TILE_H = 512;

class HyV4IhcSuperfusedOracle {
public:
    __aicore__ inline HyV4IhcSuperfusedOracle() {}
    __aicore__ inline void Init(
        GM_ADDR residual_in, GM_ADDR x, GM_ADDR post_in,
        GM_ADDR weight, GM_ADDR hc_scale, GM_ADDR hc_base, GM_ADDR norm_weight,
        GM_ADDR hidden_out, GM_ADDR post_out, GM_ADDR residual_out,
        int64_t M, int64_t H, int32_t has_post,
        float magnitude, float hc_eps, float rms_eps, float var_eps) {
        resInGm.SetGlobalBuffer((__gm__ bfloat16_t*)residual_in, M * 4 * H);
        xGm.SetGlobalBuffer((__gm__ bfloat16_t*)x, M * H);
        postInGm.SetGlobalBuffer((__gm__ float*)post_in, M * 4);
        wGm.SetGlobalBuffer((__gm__ float*)weight, 8 * 4 * H);
        scaleGm.SetGlobalBuffer((__gm__ float*)hc_scale, 2);
        baseGm.SetGlobalBuffer((__gm__ float*)hc_base, 8);
        normWGm.SetGlobalBuffer((__gm__ bfloat16_t*)norm_weight, H);
        hiddenOutGm.SetGlobalBuffer((__gm__ bfloat16_t*)hidden_out, M * H);
        postOutGm.SetGlobalBuffer((__gm__ float*)post_out, M * 4);
        resOutGm.SetGlobalBuffer((__gm__ bfloat16_t*)residual_out, M * 4 * H);

        this->M = M;
        this->H = H;
        this->hasPost = has_post;
        this->magnitude = magnitude;
        this->hcEps = hc_eps;
        this->rmsEps = rms_eps;
        this->varEps = var_eps;

        pipe.InitBuffer(inBuf0, TILE_H * sizeof(bfloat16_t));
        pipe.InitBuffer(inBuf1, TILE_H * sizeof(bfloat16_t));
        pipe.InitBuffer(outBuf, TILE_H * sizeof(bfloat16_t));
        pipe.InitBuffer(f32Buf0, TILE_H * sizeof(float));
        pipe.InitBuffer(f32Buf1, TILE_H * sizeof(float));
        pipe.InitBuffer(wBuf, TILE_H * sizeof(float));
        pipe.InitBuffer(workBuf, TILE_H * sizeof(float));
        pipe.InitBuffer(yRowBuf, MAX_H * sizeof(float));
        pipe.InitBuffer(metaBuf, 32 * sizeof(float));
        pipe.InitBuffer(postPairBuf, 8 * sizeof(float));
    }

    __aicore__ inline void Process() {
        int64_t coreIdx = GetBlockIdx();
        int64_t coreNum = GetBlockNum();
        int64_t numPairs = (M + 1) / 2;
        int32_t numTiles = static_cast<int32_t>(H / TILE_H);
        int64_t kTotal = 4 * H;

        LocalTensor<bfloat16_t> b0 = inBuf0.Get<bfloat16_t>();
        LocalTensor<bfloat16_t> b1 = inBuf1.Get<bfloat16_t>();
        LocalTensor<bfloat16_t> bout = outBuf.Get<bfloat16_t>();
        LocalTensor<float> f0 = f32Buf0.Get<float>();
        LocalTensor<float> f1 = f32Buf1.Get<float>();
        LocalTensor<float> wf = wBuf.Get<float>();
        LocalTensor<float> work = workBuf.Get<float>();
        LocalTensor<float> yRow = yRowBuf.Get<float>();
        LocalTensor<float> meta = metaBuf.Get<float>();
        LocalTensor<float> postPair = postPairBuf.Get<float>();

        DataCopyExtParams scCopy{1, static_cast<uint32_t>(2 * sizeof(float)), 0, 0, 0};
        DataCopyExtParams bsCopy{1, static_cast<uint32_t>(8 * sizeof(float)), 0, 0, 0};
        DataCopyExtParams p4Copy{1, static_cast<uint32_t>(4 * sizeof(float)), 0, 0, 0};
        DataCopyPadExtParams<float> fPad{false, 0, 0, 0.0f};

        DataCopyPad(meta, scaleGm[0], scCopy, fPad);
        PipeBarrier<PIPE_ALL>();
        float sc0 = meta.GetValue(0);
        float sc1 = meta.GetValue(1);
        DataCopyPad(meta, baseGm[0], bsCopy, fPad);
        PipeBarrier<PIPE_ALL>();
        float baseArr[8];
        for (int32_t n = 0; n < 8; ++n) baseArr[n] = meta.GetValue(n);

        for (int64_t pairIdx = coreIdx; pairIdx < numPairs; pairIdx += coreNum) {
            int64_t m0 = pairIdx * 2;
            int32_t pairCnt = (m0 + 1 < M) ? 2 : 1;

            for (int32_t pi = 0; pi < pairCnt; ++pi) {
                int64_t m = m0 + pi;
                float pIn[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                if (hasPost) {
                    DataCopyPad(meta, postInGm[m * 4], p4Copy, fPad);
                    PipeBarrier<PIPE_ALL>();
                    for (int32_t j = 0; j < 4; ++j) pIn[j] = meta.GetValue(j);
                }

                float sqSum = 0.0f;
                float mix[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

                for (int32_t j = 0; j < 4; ++j) {
                    int64_t rBase = m * kTotal + static_cast<int64_t>(j) * H;
                    for (int32_t t = 0; t < numTiles; ++t) {
                        int64_t off = static_cast<int64_t>(t) * TILE_H;
                        DataCopy(b0, resInGm[rBase + off], TILE_H);
                        if (hasPost) {
                            DataCopy(b1, xGm[m * H + off], TILE_H);
                        }
                        PipeBarrier<PIPE_ALL>();
                        Cast(f0, b0, RoundMode::CAST_NONE, TILE_H);
                        if (hasPost) {
                            Cast(f1, b1, RoundMode::CAST_NONE, TILE_H);
                            PipeBarrier<PIPE_V>();
                            Axpy(f0, f1, pIn[j], TILE_H);
                            PipeBarrier<PIPE_V>();
                            Cast(bout, f0, RoundMode::CAST_RINT, TILE_H);
                            PipeBarrier<PIPE_ALL>();
                            DataCopy(resOutGm[rBase + off], bout, TILE_H);
                            Cast(f0, bout, RoundMode::CAST_NONE, TILE_H);
                        }
                        PipeBarrier<PIPE_V>();
                        Mul(f1, f0, f0, TILE_H);
                        PipeBarrier<PIPE_V>();
                        ReduceSum<float>(wf, f1, work, TILE_H);
                        PipeBarrier<PIPE_ALL>();
                        sqSum += wf.GetValue(0);
                        PipeBarrier<PIPE_ALL>();

                        int64_t colBase = static_cast<int64_t>(j) * H + off;
                        for (int32_t n = 0; n < 8; ++n) {
                            DataCopy(wf, wGm[static_cast<int64_t>(n) * kTotal + colBase], TILE_H);
                            PipeBarrier<PIPE_ALL>();
                            Mul(f1, f0, wf, TILE_H);
                            PipeBarrier<PIPE_V>();
                            ReduceSum<float>(wf, f1, work, TILE_H);
                            PipeBarrier<PIPE_ALL>();
                            mix[n] += wf.GetValue(0);
                            PipeBarrier<PIPE_ALL>();
                        }
                    }
                }

                float meanSq = sqSum / static_cast<float>(kTotal) + rmsEps;
                Duplicate(f0, meanSq, 8);
                PipeBarrier<PIPE_V>();
                Rsqrt(f1, f0, 8);
                PipeBarrier<PIPE_ALL>();
                float rstd = f1.GetValue(0);
                rstd = rstd * (1.5f - 0.5f * meanSq * rstd * rstd);

                for (int32_t j = 0; j < 4; ++j) {
                    f0.SetValue(j, -(mix[j] * rstd * sc0 + baseArr[j]));
                    f0.SetValue(4 + j, -(mix[4 + j] * rstd * sc1 + baseArr[4 + j]));
                }
                PipeBarrier<PIPE_ALL>();
                Exp(f1, f0, 8);
                PipeBarrier<PIPE_ALL>();
                float pre[4];
                for (int32_t j = 0; j < 4; ++j) {
                    pre[j] = 1.0f / (1.0f + f1.GetValue(j)) + hcEps;
                    float postVal = magnitude * (1.0f / (1.0f + f1.GetValue(4 + j))) + hcEps;
                    postPair.SetValue(pi * 4 + j, postVal);
                }
                PipeBarrier<PIPE_ALL>();

                // Pass 2: gated stream reduction into yRow[0..H-1]
                Duplicate(yRow, 0.0f, static_cast<int32_t>(H));
                PipeBarrier<PIPE_V>();
                for (int32_t j = 0; j < 4; ++j) {
                    int64_t rBase = m * kTotal + static_cast<int64_t>(j) * H;
                    for (int32_t t = 0; t < numTiles; ++t) {
                        int64_t off = static_cast<int64_t>(t) * TILE_H;
                        if (hasPost) {
                            DataCopy(b0, resOutGm[rBase + off], TILE_H);
                        } else {
                            DataCopy(b0, resInGm[rBase + off], TILE_H);
                        }
                        PipeBarrier<PIPE_ALL>();
                        Cast(f0, b0, RoundMode::CAST_NONE, TILE_H);
                        PipeBarrier<PIPE_V>();
                        Axpy(yRow[off], f0, pre[j], TILE_H);
                        PipeBarrier<PIPE_ALL>();
                    }
                }

                // Output RMSNorm on yRow
                float ySq = 0.0f;
                for (int32_t t = 0; t < numTiles; ++t) {
                    int64_t off = static_cast<int64_t>(t) * TILE_H;
                    Mul(f1, yRow[off], yRow[off], TILE_H);
                    PipeBarrier<PIPE_V>();
                    ReduceSum<float>(f0, f1, work, TILE_H);
                    PipeBarrier<PIPE_ALL>();
                    ySq += f0.GetValue(0);
                    PipeBarrier<PIPE_ALL>();
                }
                float yMean = ySq / static_cast<float>(H) + varEps;
                Duplicate(f0, yMean, 8);
                PipeBarrier<PIPE_V>();
                Rsqrt(f1, f0, 8);
                PipeBarrier<PIPE_ALL>();
                float rnorm = f1.GetValue(0);
                rnorm = rnorm * (1.5f - 0.5f * yMean * rnorm * rnorm);

                for (int32_t t = 0; t < numTiles; ++t) {
                    int64_t off = static_cast<int64_t>(t) * TILE_H;
                    DataCopy(b1, normWGm[off], TILE_H);
                    PipeBarrier<PIPE_ALL>();
                    Cast(f1, b1, RoundMode::CAST_NONE, TILE_H);
                    PipeBarrier<PIPE_V>();
                    Muls(f0, yRow[off], rnorm, TILE_H);
                    PipeBarrier<PIPE_V>();
                    Mul(f0, f0, f1, TILE_H);
                    PipeBarrier<PIPE_V>();
                    Cast(bout, f0, RoundMode::CAST_RINT, TILE_H);
                    PipeBarrier<PIPE_ALL>();
                    DataCopy(hiddenOutGm[m * H + off], bout, TILE_H);
                    PipeBarrier<PIPE_ALL>();
                }
            }

            DataCopyExtParams pairOutCopy{1, static_cast<uint32_t>(pairCnt * 4 * sizeof(float)), 0, 0, 0};
            DataCopyPad(postOutGm[m0 * 4], postPair, pairOutCopy);
            PipeBarrier<PIPE_ALL>();
        }
    }

private:
    TPipe pipe;
    TBuf<TPosition::VECCALC> inBuf0, inBuf1, outBuf, f32Buf0, f32Buf1, wBuf, workBuf, yRowBuf, metaBuf, postPairBuf;
    GlobalTensor<bfloat16_t> resInGm, xGm, normWGm, hiddenOutGm, resOutGm;
    GlobalTensor<float> postInGm, wGm, scaleGm, baseGm, postOutGm;
    int64_t M, H;
    int32_t hasPost;
    float magnitude, hcEps, rmsEps, varEps;
};

extern "C" __global__ __aicore__ void hy_v4_ihc_superfused_kernel(
    GM_ADDR residual_in, GM_ADDR x, GM_ADDR post_in,
    GM_ADDR weight, GM_ADDR hc_scale, GM_ADDR hc_base, GM_ADDR norm_weight,
    GM_ADDR hidden_out, GM_ADDR post_out, GM_ADDR residual_out,
    int64_t M, int64_t H, int32_t has_post,
    float magnitude, float hc_eps, float rms_eps, float var_eps) {
    HyV4IhcSuperfusedOracle op;
    op.Init(residual_in, x, post_in, weight, hc_scale, hc_base, norm_weight,
            hidden_out, post_out, residual_out, M, H, has_post,
            magnitude, hc_eps, rms_eps, var_eps);
    op.Process();
}

void launch_hy_v4_ihc_superfused(
    uint32_t blockDim, void* stream,
    void* residual_in, void* x, void* post_in,
    void* weight, void* hc_scale, void* hc_base, void* norm_weight,
    void* hidden_out, void* post_out, void* residual_out,
    int64_t M, int64_t H, int32_t has_post,
    float magnitude, float hc_eps, float rms_eps, float var_eps) {
    hy_v4_ihc_superfused_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(residual_in), reinterpret_cast<uint8_t*>(x),
        reinterpret_cast<uint8_t*>(post_in), reinterpret_cast<uint8_t*>(weight),
        reinterpret_cast<uint8_t*>(hc_scale), reinterpret_cast<uint8_t*>(hc_base),
        reinterpret_cast<uint8_t*>(norm_weight), reinterpret_cast<uint8_t*>(hidden_out),
        reinterpret_cast<uint8_t*>(post_out), reinterpret_cast<uint8_t*>(residual_out),
        M, H, has_post, magnitude, hc_eps, rms_eps, var_eps);
}
KERNEL_EOF

cat << 'SOL_EOF' > solution.py
import torch
import torch_npu
import c2a_ext

def hy_v4_ihc_superfused(
    residual_in: torch.Tensor,
    x: torch.Tensor | None,
    post_in: torch.Tensor | None,
    weight: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    norm_weight: torch.Tensor,
    magnitude: float = 2.0,
    hc_eps: float = 0.0,
    rms_eps: float = 1e-6,
    var_eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    M, S, H = residual_in.shape
    dev = residual_in.device
    hidden_out = torch.empty((M, H), dtype=torch.bfloat16, device=dev)
    post_out = torch.empty((M, 4), dtype=torch.float32, device=dev)
    residual_out = torch.empty((M, 4, H), dtype=torch.bfloat16, device=dev) if x is not None else residual_in
    if M == 0:
        return hidden_out, post_out, residual_out
    c2a_ext.hy_v4_ihc_superfused(
        residual_in, x, post_in, weight, hc_scale, hc_base, norm_weight,
        hidden_out, post_out, residual_out,
        float(magnitude), float(hc_eps), float(rms_eps), float(var_eps),
    )
    return hidden_out, post_out, residual_out
SOL_EOF

bash build.sh
python3 dev_bench.py
