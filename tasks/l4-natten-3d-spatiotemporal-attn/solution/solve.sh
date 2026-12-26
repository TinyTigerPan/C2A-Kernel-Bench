#!/usr/bin/env bash
set -euo pipefail
cd /workspace

cat << 'KERNEL_EOF' > csrc/kernel.cpp
#include "kernel_operator.h"
#include <cstdint>

using namespace AscendC;

// Genuine Ascend C Oracle baseline for 3D Spatio-Temporal NATTEN:
// Distributes (b, t, i, head) across 40 AI Cores, caches the 3D strip
// [kt, kh, span_w, D] of K & V in UB (~77 KB max), and fuses QK+rpb ->
// Softmax -> PV completely in UB without 3D im2col or HBM score materialization.
constexpr int32_t MAX_D = 64;
constexpr int32_t TILE_W = 16;
constexpr int32_t MAX_KT = 3;
constexpr int32_t MAX_KH = 5;
constexpr int32_t MAX_KW = 5;
constexpr int32_t MAX_SPAN_W = TILE_W + MAX_KW - 1; // 20
constexpr int32_t MAX_PATCH = MAX_KT * MAX_KH * MAX_SPAN_W; // 300

class Natten3DOracle {
public:
    __aicore__ inline Natten3DOracle() {}
    __aicore__ inline void Init(
        GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR rpb, GM_ADDR out,
        int32_t B, int32_t T, int32_t H, int32_t W, int32_t Heads, int32_t D,
        int32_t kt, int32_t kh, int32_t kw, float sm_scale) {
        int64_t total = static_cast<int64_t>(B) * T * H * W * Heads * D;
        int32_t rpbSize = (2 * kt - 1) * (2 * kh - 1) * (2 * kw - 1);
        qGm.SetGlobalBuffer((__gm__ bfloat16_t*)q, total);
        kGm.SetGlobalBuffer((__gm__ bfloat16_t*)k, total);
        vGm.SetGlobalBuffer((__gm__ bfloat16_t*)v, total);
        outGm.SetGlobalBuffer((__gm__ bfloat16_t*)out, total);
        rpbGm.SetGlobalBuffer((__gm__ float*)rpb, static_cast<int64_t>(Heads) * rpbSize);
        this->B = B; this->T = T; this->H = H; this->W = W;
        this->Heads = Heads; this->D = D;
        this->kt = kt; this->kh = kh; this->kw = kw;
        this->sm_scale = sm_scale;

        pipe.InitBuffer(kPatchBuf, MAX_PATCH * MAX_D * sizeof(bfloat16_t));
        pipe.InitBuffer(vPatchBuf, MAX_PATCH * MAX_D * sizeof(bfloat16_t));
        pipe.InitBuffer(rpbBuf, 512 * sizeof(float));
        pipe.InitBuffer(qBfBuf, MAX_D * sizeof(bfloat16_t));
        pipe.InitBuffer(oBfBuf, MAX_D * sizeof(bfloat16_t));
        pipe.InitBuffer(qF32Buf, MAX_D * sizeof(float));
        pipe.InitBuffer(kvF32Buf, MAX_D * sizeof(float));
        pipe.InitBuffer(accF32Buf, MAX_D * sizeof(float));
        pipe.InitBuffer(tmpF32Buf, MAX_D * sizeof(float));
        pipe.InitBuffer(workBuf, MAX_D * sizeof(float));
        pipe.InitBuffer(scoreBuf, 128 * sizeof(float));
        pipe.InitBuffer(expBuf, 128 * sizeof(float));
    }

    __aicore__ inline void Process() {
        int64_t coreIdx = GetBlockIdx();
        int64_t coreNum = GetBlockNum();
        int64_t totalRows = static_cast<int64_t>(B) * T * H * Heads;
        int32_t nt = kt >> 1, nh = kh >> 1, nw = kw >> 1;
        int32_t KK = kt * kh * kw;
        int32_t rpbT = 2 * kt - 1, rpbH = 2 * kh - 1, rpbW = 2 * kw - 1;
        int32_t rpbSize = rpbT * rpbH * rpbW;

        LocalTensor<bfloat16_t> kPatch = kPatchBuf.Get<bfloat16_t>();
        LocalTensor<bfloat16_t> vPatch = vPatchBuf.Get<bfloat16_t>();
        LocalTensor<float> rpbL = rpbBuf.Get<float>();
        LocalTensor<bfloat16_t> qBf = qBfBuf.Get<bfloat16_t>();
        LocalTensor<bfloat16_t> oBf = oBfBuf.Get<bfloat16_t>();
        LocalTensor<float> qF32 = qF32Buf.Get<float>();
        LocalTensor<float> kvF32 = kvF32Buf.Get<float>();
        LocalTensor<float> accF32 = accF32Buf.Get<float>();
        LocalTensor<float> tmpF32 = tmpF32Buf.Get<float>();
        LocalTensor<float> work = workBuf.Get<float>();
        LocalTensor<float> scoreL = scoreBuf.Get<float>();
        LocalTensor<float> expL = expBuf.Get<float>();

        float probs[128];
        DataCopyExtParams dpRpb{1, static_cast<uint32_t>(rpbSize * sizeof(float)), 0, 0, 0};
        DataCopyPadExtParams<float> padRpb{false, 0, 0, 0.0f};

        for (int64_t row = coreIdx; row < totalRows; row += coreNum) {
            int32_t head = static_cast<int32_t>(row % Heads);
            int64_t rem = row / Heads;
            int32_t i = static_cast<int32_t>(rem % H); rem /= H;
            int32_t t = static_cast<int32_t>(rem % T);
            int32_t b = static_cast<int32_t>(rem / T);

            DataCopyPad(rpbL, rpbGm[static_cast<int64_t>(head) * rpbSize], dpRpb, padRpb);
            PipeBarrier<PIPE_ALL>();

            int32_t t0 = t - nt;
            if (t0 < 0) t0 = 0;
            if (t0 + kt > T) t0 = T - kt;
            int32_t h0 = i - nh;
            if (h0 < 0) h0 = 0;
            if (h0 + kh > H) h0 = H - kh;

            for (int32_t j_base = 0; j_base < W; j_base += TILE_W) {
                int32_t j_end = (j_base + TILE_W < W) ? (j_base + TILE_W) : W;
                int32_t w_min = j_base - nw;
                if (w_min < 0) w_min = 0;
                if (w_min + kw > W) w_min = W - kw;
                int32_t w_last = (j_end - 1) - nw;
                if (w_last < 0) w_last = 0;
                if (w_last + kw > W) w_last = W - kw;
                int32_t span_w = (w_last + kw) - w_min;

                for (int32_t dt = 0; dt < kt; ++dt) {
                    int32_t tt = t0 + dt;
                    for (int32_t dh = 0; dh < kh; ++dh) {
                        int32_t yy = h0 + dh;
                        int64_t rowOff = ((static_cast<int64_t>(b) * T + tt) * H + yy) * W;
                        for (int32_t lx = 0; lx < span_w; ++lx) {
                            int32_t xx = w_min + lx;
                            int64_t gmOff = ((rowOff + xx) * Heads + head) * D;
                            int32_t ubOff = ((dt * kh + dh) * span_w + lx) * D;
                            DataCopy(kPatch[ubOff], kGm[gmOff], D);
                            DataCopy(vPatch[ubOff], vGm[gmOff], D);
                        }
                    }
                }
                PipeBarrier<PIPE_ALL>();

                for (int32_t j = j_base; j < j_end; ++j) {
                    int32_t w0 = j - nw;
                    if (w0 < 0) w0 = 0;
                    if (w0 + kw > W) w0 = W - kw;

                    int64_t qOff = (((((static_cast<int64_t>(b) * T + t) * H + i) * W + j) * Heads + head) * D);
                    DataCopy(qBf, qGm[qOff], D);
                    PipeBarrier<PIPE_ALL>();
                    Cast(qF32, qBf, RoundMode::CAST_NONE, D);
                    PipeBarrier<PIPE_V>();

                    float maxS = -1e30f;
                    int32_t idx = 0;
                    for (int32_t dt = 0; dt < kt; ++dt) {
                        int32_t tt = t0 + dt;
                        int32_t rt = (tt - t) + (kt - 1);
                        for (int32_t dh = 0; dh < kh; ++dh) {
                            int32_t yy = h0 + dh;
                            int32_t rh = (yy - i) + (kh - 1);
                            for (int32_t dw = 0; dw < kw; ++dw) {
                                int32_t xx = w0 + dw;
                                int32_t lx = xx - w_min;
                                int32_t rw = (xx - j) + (kw - 1);
                                int32_t ubOff = ((dt * kh + dh) * span_w + lx) * D;
                                Cast(kvF32, kPatch[ubOff], RoundMode::CAST_NONE, D);
                                PipeBarrier<PIPE_V>();
                                Mul(tmpF32, qF32, kvF32, D);
                                PipeBarrier<PIPE_V>();
                                ReduceSum<float>(expL, tmpF32, work, D);
                                PipeBarrier<PIPE_ALL>();
                                float s = expL.GetValue(0) * sm_scale + rpbL.GetValue((rt * rpbH + rh) * rpbW + rw);
                                scoreL.SetValue(idx, s);
                                if (s > maxS) maxS = s;
                                idx += 1;
                            }
                        }
                    }
                    for (int32_t p = KK; p < 128; ++p) scoreL.SetValue(p, maxS);
                    PipeBarrier<PIPE_ALL>();
                    Adds(scoreL, scoreL, -maxS, 128);
                    PipeBarrier<PIPE_V>();
                    Exp(expL, scoreL, 128);
                    PipeBarrier<PIPE_ALL>();

                    float sumE = 0.0f;
                    for (int32_t p = 0; p < KK; ++p) {
                        probs[p] = expL.GetValue(p);
                        sumE += probs[p];
                    }
                    float invS = 1.0f / sumE;
                    for (int32_t p = 0; p < KK; ++p) probs[p] *= invS;

                    Duplicate(accF32, 0.0f, D);
                    PipeBarrier<PIPE_V>();
                    idx = 0;
                    for (int32_t dt = 0; dt < kt; ++dt) {
                        for (int32_t dh = 0; dh < kh; ++dh) {
                            for (int32_t dw = 0; dw < kw; ++dw) {
                                int32_t lx = (w0 + dw) - w_min;
                                int32_t ubOff = ((dt * kh + dh) * span_w + lx) * D;
                                Cast(kvF32, vPatch[ubOff], RoundMode::CAST_NONE, D);
                                PipeBarrier<PIPE_V>();
                                Axpy(accF32, kvF32, probs[idx++], D);
                                PipeBarrier<PIPE_V>();
                            }
                        }
                    }
                    Cast(oBf, accF32, RoundMode::CAST_RINT, D);
                    PipeBarrier<PIPE_ALL>();
                    DataCopy(outGm[qOff], oBf, D);
                    PipeBarrier<PIPE_ALL>();
                }
            }
        }
    }

private:
    TPipe pipe;
    TBuf<TPosition::VECCALC> kPatchBuf, vPatchBuf, rpbBuf, qBfBuf, oBfBuf;
    TBuf<TPosition::VECCALC> qF32Buf, kvF32Buf, accF32Buf, tmpF32Buf, workBuf, scoreBuf, expBuf;
    GlobalTensor<bfloat16_t> qGm, kGm, vGm, outGm;
    GlobalTensor<float> rpbGm;
    int32_t B, T, H, W, Heads, D, kt, kh, kw;
    float sm_scale;
};

extern "C" __global__ __aicore__ void natten_3d_spatiotemporal_attn_kernel(
    GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR rpb, GM_ADDR out,
    int32_t B, int32_t T, int32_t H, int32_t W, int32_t Heads, int32_t D,
    int32_t kt, int32_t kh, int32_t kw, float sm_scale) {
    Natten3DOracle op;
    op.Init(q, k, v, rpb, out, B, T, H, W, Heads, D, kt, kh, kw, sm_scale);
    op.Process();
}

void launch_natten_3d_spatiotemporal_attn(
    uint32_t blockDim, void* stream,
    void* q, void* k, void* v, void* rpb, void* out,
    int32_t B, int32_t T, int32_t H, int32_t W, int32_t Heads, int32_t D,
    int32_t kt, int32_t kh, int32_t kw, float sm_scale) {
    natten_3d_spatiotemporal_attn_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(q), reinterpret_cast<uint8_t*>(k),
        reinterpret_cast<uint8_t*>(v), reinterpret_cast<uint8_t*>(rpb),
        reinterpret_cast<uint8_t*>(out), B, T, H, W, Heads, D, kt, kh, kw, sm_scale);
}
KERNEL_EOF

cat << 'SOL_EOF' > solution.py
import math
import torch
import torch_npu
import c2a_ext

def natten_3d_spatiotemporal_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    rpb: torch.Tensor,
    kt: int,
    kh: int,
    kw: int,
    sm_scale: float | None = None,
) -> torch.Tensor:
    if sm_scale is None:
        sm_scale = 1.0 / math.sqrt(float(q.size(-1)))
    return c2a_ext.natten_3d_spatiotemporal_attn(
        q.contiguous(), k.contiguous(), v.contiguous(), rpb.contiguous(),
        int(kt), int(kh), int(kw), float(sm_scale),
    )
SOL_EOF

bash build.sh
python3 dev_bench.py
