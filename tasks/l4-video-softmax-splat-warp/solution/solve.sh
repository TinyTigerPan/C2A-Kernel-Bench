#!/usr/bin/env bash
set -euo pipefail
cd /workspace

cat << 'KERNEL_EOF' > csrc/kernel.cpp
#include "kernel_operator.h"
#include <cstdint>

using namespace AscendC;

constexpr int32_t ACC_FLOATS = 24576; // 96 KB UB accumulator for [den + c_chunk * num]
constexpr int32_t ROW_MAX_W  = 2048;  // 8 KB per row buffer (supports W <= 2048)
constexpr int32_t IMG_ROW_F  = 8192;  // 32 KB for C * W source row cache

__aicore__ inline int32_t asc_floor_i32(float x) {
    int32_t i = static_cast<int32_t>(x);
    return (static_cast<float>(i) > x) ? (i - 1) : i;
}

class VideoSoftSplatOracle {
public:
    __aicore__ inline VideoSoftSplatOracle() {}
    __aicore__ inline void Init(
        GM_ADDR img, GM_ADDR flow, GM_ADDR metric, GM_ADDR out,
        int32_t B, int32_t C, int32_t H, int32_t W) {
        this->B = B; this->C = C; this->H = H; this->W = W;
        this->HW = static_cast<int64_t>(H) * W;
        imgGm.SetGlobalBuffer((__gm__ float*)img, static_cast<int64_t>(B) * C * HW);
        flowGm.SetGlobalBuffer((__gm__ float*)flow, static_cast<int64_t>(B) * 2 * HW);
        metGm.SetGlobalBuffer((__gm__ float*)metric, static_cast<int64_t>(B) * HW);
        outGm.SetGlobalBuffer((__gm__ float*)out, static_cast<int64_t>(B) * C * HW);

        // Total UB = 96 + 8*4 + 32 + 1 = 161 KB (< 192 KB)
        pipe.InitBuffer(accBuf,    ACC_FLOATS * sizeof(float));
        pipe.InitBuffer(fyBuf,     ROW_MAX_W * sizeof(float));
        pipe.InitBuffer(fxBuf,     ROW_MAX_W * sizeof(float));
        pipe.InitBuffer(mBuf,      ROW_MAX_W * sizeof(float));
        pipe.InitBuffer(ezBuf,     ROW_MAX_W * sizeof(float));
        pipe.InitBuffer(imgRowBuf, IMG_ROW_F * sizeof(float));
    }

    __aicore__ inline void Process() {
        int32_t coreIdx = GetBlockIdx();
        int32_t coreNum = GetBlockNum();

        LocalTensor<float> acc    = accBuf.Get<float>();
        LocalTensor<float> ubFy   = fyBuf.Get<float>();
        LocalTensor<float> ubFx   = fxBuf.Get<float>();
        LocalTensor<float> ubM    = mBuf.Get<float>();
        LocalTensor<float> ubEz   = ezBuf.Get<float>();
        LocalTensor<float> ubImg  = imgRowBuf.Get<float>();

        int32_t wAl = ((W + 7) / 8) * 8;
        int32_t maxBandH = ACC_FLOATS / ((C + 1) * wAl);
        if (maxBandH > 16) maxBandH = 16;
        int32_t bandH = (maxBandH >= 1) ? maxBandH : 1;
        int32_t bandsPerBatch = (H + bandH - 1) / bandH;
        int32_t totalBands = B * bandsPerBatch;

        DataCopyExtParams rowCp{1, static_cast<uint32_t>(W * sizeof(float)), 0, 0, 0};
        DataCopyPadExtParams<float> fPad{false, 0, 0, 0.0f};

        for (int32_t bid = coreIdx; bid < totalBands; bid += coreNum) {
            int32_t b = bid / bandsPerBatch;
            int32_t bIdx = bid % bandsPerBatch;
            int32_t ty0 = bIdx * bandH;
            int32_t ty1 = ty0 + bandH;
            if (ty1 > H) ty1 = H;
            int32_t th = ty1 - ty0;
            int32_t planeF = ((th * W + 7) / 8) * 8;

            int32_t maxCChunk = (ACC_FLOATS / planeF) - 1;
            if (maxCChunk > C) maxCChunk = C;
            if (maxCChunk > IMG_ROW_F / wAl) maxCChunk = IMG_ROW_F / wAl;
            if (maxCChunk < 1) maxCChunk = 1;

            int64_t bFlowX = (static_cast<int64_t>(b) * 2 + 0) * HW;
            int64_t bFlowY = (static_cast<int64_t>(b) * 2 + 1) * HW;
            int64_t bMet   = static_cast<int64_t>(b) * HW;

            for (int32_t c0 = 0; c0 < C; c0 += maxCChunk) {
                int32_t cCnt = (c0 + maxCChunk <= C) ? maxCChunk : (C - c0);
                int32_t totalAccF = (cCnt + 1) * planeF;
                Duplicate(acc, 0.0f, totalAccF);
                PipeBarrier<PIPE_ALL>();

                for (int32_t sy = 0; sy < H; ++sy) {
                    int64_t rOff = static_cast<int64_t>(sy) * W;
                    DataCopyPad(ubFy, flowGm[bFlowY + rOff], rowCp, fPad);
                    PipeBarrier<PIPE_ALL>();
                    Adds(ubFy, ubFy, static_cast<float>(sy), wAl);
                    PipeBarrier<PIPE_ALL>();

                    // Fast row bounding-box pruning in UB
                    float minFy = ubFy.GetValue(0);
                    float maxFy = minFy;
                    for (int32_t x = 1; x < W; ++x) {
                        float v = ubFy.GetValue(x);
                        if (v < minFy) minFy = v;
                        if (v > maxFy) maxFy = v;
                    }
                    if (maxFy < static_cast<float>(ty0 - 1) || minFy >= static_cast<float>(ty1)) {
                        continue;
                    }

                    DataCopyPad(ubFx, flowGm[bFlowX + rOff], rowCp, fPad);
                    DataCopyPad(ubM,  metGm[bMet + rOff], rowCp, fPad);
                    for (int32_t cc = 0; cc < cCnt; ++cc) {
                        int64_t imgOff = (static_cast<int64_t>(b) * C + (c0 + cc)) * HW + rOff;
                        DataCopyPad(ubImg[cc * wAl], imgGm[imgOff], rowCp, fPad);
                    }
                    PipeBarrier<PIPE_ALL>();

                    // Vector clamp [-20, 20] + Exp (zero <cmath>)
                    Mins(ubM, ubM, 20.0f, wAl);
                    PipeBarrier<PIPE_V>();
                    Maxs(ubM, ubM, -20.0f, wAl);
                    PipeBarrier<PIPE_V>();
                    Exp(ubEz, ubM, wAl);
                    PipeBarrier<PIPE_ALL>();

                    for (int32_t sx = 0; sx < W; ++sx) {
                        float fy = ubFy.GetValue(sx);
                        int32_t y0 = asc_floor_i32(fy);
                        int32_t y1 = y0 + 1;
                        if (y1 < ty0 || y0 >= ty1) continue;

                        float fx = static_cast<float>(sx) + ubFx.GetValue(sx);
                        int32_t x0 = asc_floor_i32(fx);
                        int32_t x1 = x0 + 1;
                        if (x1 < 0 || x0 >= W) continue;

                        float ez = ubEz.GetValue(sx);
                        float wx1 = fx - static_cast<float>(x0);
                        float wx0 = 1.0f - wx1;
                        float wy1 = fy - static_cast<float>(y0);
                        float wy0 = 1.0f - wy1;

                        // Corner (y0, x0) & (y0, x1)
                        if (y0 >= ty0 && y0 < ty1) {
                            int32_t rowBase = (y0 - ty0) * W;
                            if (x0 >= 0 && x0 < W) {
                                float w = wx0 * wy0 * ez;
                                int32_t off = rowBase + x0;
                                acc.SetValue(off, acc.GetValue(off) + w);
                                for (int32_t cc = 0; cc < cCnt; ++cc) {
                                    int32_t noff = (cc + 1) * planeF + off;
                                    acc.SetValue(noff, acc.GetValue(noff) + w * ubImg.GetValue(cc * wAl + sx));
                                }
                            }
                            if (x1 >= 0 && x1 < W) {
                                float w = wx1 * wy0 * ez;
                                int32_t off = rowBase + x1;
                                acc.SetValue(off, acc.GetValue(off) + w);
                                for (int32_t cc = 0; cc < cCnt; ++cc) {
                                    int32_t noff = (cc + 1) * planeF + off;
                                    acc.SetValue(noff, acc.GetValue(noff) + w * ubImg.GetValue(cc * wAl + sx));
                                }
                            }
                        }
                        // Corner (y1, x0) & (y1, x1)
                        if (y1 >= ty0 && y1 < ty1) {
                            int32_t rowBase = (y1 - ty0) * W;
                            if (x0 >= 0 && x0 < W) {
                                float w = wx0 * wy1 * ez;
                                int32_t off = rowBase + x0;
                                acc.SetValue(off, acc.GetValue(off) + w);
                                for (int32_t cc = 0; cc < cCnt; ++cc) {
                                    int32_t noff = (cc + 1) * planeF + off;
                                    acc.SetValue(noff, acc.GetValue(noff) + w * ubImg.GetValue(cc * wAl + sx));
                                }
                            }
                            if (x1 >= 0 && x1 < W) {
                                float w = wx1 * wy1 * ez;
                                int32_t off = rowBase + x1;
                                acc.SetValue(off, acc.GetValue(off) + w);
                                for (int32_t cc = 0; cc < cCnt; ++cc) {
                                    int32_t noff = (cc + 1) * planeF + off;
                                    acc.SetValue(noff, acc.GetValue(noff) + w * ubImg.GetValue(cc * wAl + sx));
                                }
                            }
                        }
                    }
                }

                // Vector normalization: out = num / (den + 1e-7f) (exact 0 where den == 0 since num == 0)
                PipeBarrier<PIPE_ALL>();
                Adds(acc, acc, 1e-7f, planeF);
                PipeBarrier<PIPE_V>();
                for (int32_t cc = 0; cc < cCnt; ++cc) {
                    Div(acc[(cc + 1) * planeF], acc[(cc + 1) * planeF], acc, planeF);
                }
                PipeBarrier<PIPE_ALL>();

                DataCopyExtParams outCp{1, static_cast<uint32_t>(th * W * sizeof(float)), 0, 0, 0};
                for (int32_t cc = 0; cc < cCnt; ++cc) {
                    int64_t outOff = (static_cast<int64_t>(b) * C + (c0 + cc)) * HW + static_cast<int64_t>(ty0) * W;
                    DataCopyPad(outGm[outOff], acc[(cc + 1) * planeF], outCp);
                }
                PipeBarrier<PIPE_ALL>();
            }
        }
    }

private:
    TPipe pipe;
    TBuf<QuePosition::VECCALC> accBuf, fyBuf, fxBuf, mBuf, ezBuf, imgRowBuf;
    GlobalTensor<float> imgGm, flowGm, metGm, outGm;
    int32_t B, C, H, W;
    int64_t HW;
};

extern "C" __global__ __aicore__ void video_softmax_splat_warp_kernel(
    GM_ADDR img, GM_ADDR flow, GM_ADDR metric, GM_ADDR out,
    int32_t B, int32_t C, int32_t H, int32_t W) {
    VideoSoftSplatOracle op;
    op.Init(img, flow, metric, out, B, C, H, W);
    op.Process();
}

void launch_video_softmax_splat_warp(
    uint32_t blockDim, void* stream,
    void* img, void* flow, void* metric, void* out,
    int32_t B, int32_t C, int32_t H, int32_t W) {
    video_softmax_splat_warp_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(img), reinterpret_cast<uint8_t*>(flow),
        reinterpret_cast<uint8_t*>(metric), reinterpret_cast<uint8_t*>(out),
        B, C, H, W);
}
KERNEL_EOF

cat << 'SOL_EOF' > solution.py
import torch
import torch_npu
import c2a_ext

def video_softmax_splat_warp(
    img: torch.Tensor,
    flow: torch.Tensor,
    metric: torch.Tensor,
) -> torch.Tensor:
    return c2a_ext.video_softmax_splat_warp(
        img.contiguous(),
        flow.contiguous(),
        metric.contiguous(),
    )
SOL_EOF

bash build.sh
