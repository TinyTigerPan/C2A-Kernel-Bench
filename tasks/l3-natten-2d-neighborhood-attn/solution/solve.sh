#!/usr/bin/env bash
set -euo pipefail
cd /workspace

cat << 'KERNEL_EOF' > csrc/kernel.cpp
#include "kernel_operator.h"
#include <cstdint>

using namespace AscendC;

// Clean Ascend C Oracle baseline: distributes (b, i, head) across 40 cores,
// caches a horizontal K x (TILE_W + K - 1) strip of K & V in UB (~40 KB) so
// horizontal neighbors are reused without re-reading HBM, and fuses QK+rpb->
// Softmax->PV in UB without materializing [B,H,W,Heads,K*K] to HBM.
// Leaves big headroom for 2D vertical+horizontal tile reuse, Cube GEMM, & multi-head bursts!
constexpr int32_t D_DIM = 64;
constexpr int32_t TILE_W = 16;
constexpr int32_t MAX_K = 7;
constexpr int32_t MAX_SPAN_W = TILE_W + MAX_K - 1; // 22
constexpr int32_t MAX_PATCH = MAX_K * MAX_SPAN_W;  // 154

class Natten2DOracle {
public:
    __aicore__ inline Natten2DOracle() {}
    __aicore__ inline void Init(
        GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR rpb, GM_ADDR out,
        int32_t B, int32_t H, int32_t W, int32_t Heads, int32_t D, int32_t KS, float scale) {
        int64_t total = static_cast<int64_t>(B) * H * W * Heads * D;
        int32_t rpbS = 2 * KS - 1;
        qGm.SetGlobalBuffer((__gm__ bfloat16_t*)q, total);
        kGm.SetGlobalBuffer((__gm__ bfloat16_t*)k, total);
        vGm.SetGlobalBuffer((__gm__ bfloat16_t*)v, total);
        outGm.SetGlobalBuffer((__gm__ bfloat16_t*)out, total);
        rpbGm.SetGlobalBuffer((__gm__ float*)rpb, static_cast<int64_t>(Heads) * rpbS * rpbS);
        this->B = B; this->H = H; this->W = W; this->Heads = Heads;
        this->D = D; this->KS = KS; this->scale = scale;

        pipe.InitBuffer(kPatchBuf, MAX_PATCH * D_DIM * sizeof(bfloat16_t));
        pipe.InitBuffer(vPatchBuf, MAX_PATCH * D_DIM * sizeof(bfloat16_t));
        pipe.InitBuffer(rpbBuf, 256 * sizeof(float));
        pipe.InitBuffer(qBfBuf, D_DIM * sizeof(bfloat16_t));
        pipe.InitBuffer(oBfBuf, D_DIM * sizeof(bfloat16_t));
        pipe.InitBuffer(qF32Buf, D_DIM * sizeof(float));
        pipe.InitBuffer(kvF32Buf, D_DIM * sizeof(float));
        pipe.InitBuffer(accF32Buf, D_DIM * sizeof(float));
        pipe.InitBuffer(tmpF32Buf, D_DIM * sizeof(float));
        pipe.InitBuffer(workBuf, D_DIM * sizeof(float));
        pipe.InitBuffer(scoreBuf, 64 * sizeof(float));
        pipe.InitBuffer(expBuf, 64 * sizeof(float));
    }

    __aicore__ inline void Process() {
        int64_t coreIdx = GetBlockIdx();
        int64_t coreNum = GetBlockNum();
        int64_t totalRows = static_cast<int64_t>(B) * H * Heads;
        int32_t nh = KS >> 1;
        int32_t KK = KS * KS;
        int32_t rpbS = 2 * KS - 1;
        int32_t rpbSize = rpbS * rpbS;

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

        float probs[49];
        DataCopyExtParams dpRpb{1, static_cast<uint32_t>(rpbSize * sizeof(float)), 0, 0, 0};
        DataCopyPadExtParams<float> padRpb{false, 0, 0, 0.0f};

        for (int64_t row = coreIdx; row < totalRows; row += coreNum) {
            int32_t head = static_cast<int32_t>(row % Heads);
            int64_t rem = row / Heads;
            int32_t i = static_cast<int32_t>(rem % H);
            int32_t b = static_cast<int32_t>(rem / H);

            DataCopyPad(rpbL, rpbGm[static_cast<int64_t>(head) * rpbSize], dpRpb, padRpb);
            PipeBarrier<PIPE_ALL>();

            int32_t ni_start = i - nh;
            if (ni_start < 0) ni_start = 0;
            if (ni_start + KS > H) ni_start = H - KS;

            for (int32_t j_base = 0; j_base < W; j_base += TILE_W) {
                int32_t j_end = (j_base + TILE_W < W) ? (j_base + TILE_W) : W;
                int32_t nj_min = j_base - nh;
                if (nj_min < 0) nj_min = 0;
                if (nj_min + KS > W) nj_min = W - KS;
                int32_t nj_last = (j_end - 1) - nh;
                if (nj_last < 0) nj_last = 0;
                if (nj_last + KS > W) nj_last = W - KS;
                int32_t span_w = (nj_last + KS) - nj_min;

                // Load K and V strip [KS, span_w, D] for this head into UB
                for (int32_t ki = 0; ki < KS; ++ki) {
                    int32_t y = ni_start + ki;
                    int64_t rowOff = (static_cast<int64_t>(b) * H + y) * W;
                    for (int32_t lx = 0; lx < span_w; ++lx) {
                        int32_t x = nj_min + lx;
                        int64_t gmOff = ((rowOff + x) * Heads + head) * D_DIM;
                        int32_t ubOff = (ki * span_w + lx) * D_DIM;
                        DataCopy(kPatch[ubOff], kGm[gmOff], D_DIM);
                        DataCopy(vPatch[ubOff], vGm[gmOff], D_DIM);
                    }
                }
                PipeBarrier<PIPE_ALL>();

                for (int32_t j = j_base; j < j_end; ++j) {
                    int32_t nj_start = j - nh;
                    if (nj_start < 0) nj_start = 0;
                    if (nj_start + KS > W) nj_start = W - KS;

                    int64_t qOff = (((static_cast<int64_t>(b) * H + i) * W + j) * Heads + head) * D_DIM;
                    DataCopy(qBf, qGm[qOff], D_DIM);
                    PipeBarrier<PIPE_ALL>();
                    Cast(qF32, qBf, RoundMode::CAST_NONE, D_DIM);
                    PipeBarrier<PIPE_V>();

                    float maxS = -1e30f;
                    int32_t idx = 0;
                    for (int32_t ki = 0; ki < KS; ++ki) {
                        int32_t y = ni_start + ki;
                        int32_t rpb_i = (y - i) + (KS - 1);
                        for (int32_t kj = 0; kj < KS; ++kj) {
                            int32_t x = nj_start + kj;
                            int32_t lx = x - nj_min;
                            int32_t rpb_j = (x - j) + (KS - 1);
                            Cast(kvF32, kPatch[(ki * span_w + lx) * D_DIM], RoundMode::CAST_NONE, D_DIM);
                            PipeBarrier<PIPE_V>();
                            Mul(tmpF32, qF32, kvF32, D_DIM);
                            PipeBarrier<PIPE_V>();
                            ReduceSum<float>(expL, tmpF32, work, D_DIM);
                            PipeBarrier<PIPE_ALL>();
                            float s = expL.GetValue(0) * scale + rpbL.GetValue(rpb_i * rpbS + rpb_j);
                            scoreL.SetValue(idx, s);
                            if (s > maxS) maxS = s;
                            idx += 1;
                        }
                    }
                    for (int32_t t = KK; t < 64; ++t) scoreL.SetValue(t, maxS);
                    PipeBarrier<PIPE_ALL>();
                    Adds(scoreL, scoreL, -maxS, 64);
                    PipeBarrier<PIPE_V>();
                    Exp(expL, scoreL, 64);
                    PipeBarrier<PIPE_ALL>();

                    float sumE = 0.0f;
                    for (int32_t t = 0; t < KK; ++t) {
                        probs[t] = expL.GetValue(t);
                        sumE += probs[t];
                    }
                    float invS = 1.0f / sumE;
                    for (int32_t t = 0; t < KK; ++t) probs[t] *= invS;

                    Duplicate(accF32, 0.0f, D_DIM);
                    PipeBarrier<PIPE_V>();
                    idx = 0;
                    for (int32_t ki = 0; ki < KS; ++ki) {
                        for (int32_t kj = 0; kj < KS; ++kj) {
                            int32_t lx = (nj_start + kj) - nj_min;
                            Cast(kvF32, vPatch[(ki * span_w + lx) * D_DIM], RoundMode::CAST_NONE, D_DIM);
                            PipeBarrier<PIPE_V>();
                            Axpy(accF32, kvF32, probs[idx++], D_DIM);
                            PipeBarrier<PIPE_V>();
                        }
                    }
                    Cast(oBf, accF32, RoundMode::CAST_RINT, D_DIM);
                    PipeBarrier<PIPE_ALL>();
                    DataCopy(outGm[qOff], oBf, D_DIM);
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
    int32_t B, H, W, Heads, D, KS;
    float scale;
};

extern "C" __global__ __aicore__ void natten_2d_neighborhood_attn_kernel(
    GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR rpb, GM_ADDR out,
    int32_t B, int32_t H, int32_t W, int32_t Heads, int32_t D, int32_t KS, float scale) {
    Natten2DOracle op;
    op.Init(q, k, v, rpb, out, B, H, W, Heads, D, KS, scale);
    op.Process();
}

void launch_natten_2d_neighborhood_attn(
    uint32_t blockDim, void* stream,
    void* q, void* k, void* v, void* rpb, void* out,
    int32_t B, int32_t H, int32_t W, int32_t Heads, int32_t D, int32_t KS, float scale) {
    natten_2d_neighborhood_attn_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(q), reinterpret_cast<uint8_t*>(k),
        reinterpret_cast<uint8_t*>(v), reinterpret_cast<uint8_t*>(rpb),
        reinterpret_cast<uint8_t*>(out), B, H, W, Heads, D, KS, scale);
}

KERNEL_EOF

cat << 'SOL_EOF' > solution.py
import math
import torch
import torch_npu
import c2a_ext

def natten_2d_neighborhood_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    rpb: torch.Tensor,
    kernel_size: int,
    scale: float | None = None,
) -> torch.Tensor:
    if scale is None:
        scale = 1.0 / math.sqrt(float(q.size(-1)))
    return c2a_ext.natten_2d_neighborhood_attn(
        q.contiguous(), k.contiguous(), v.contiguous(), rpb.contiguous(),
        int(kernel_size), float(scale),
    )

SOL_EOF

bash build.sh
python3 dev_bench.py
