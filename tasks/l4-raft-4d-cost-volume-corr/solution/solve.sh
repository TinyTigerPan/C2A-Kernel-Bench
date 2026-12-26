#!/usr/bin/env bash
set -euo pipefail
cd /workspace

cat << 'KERNEL_EOF' > csrc/kernel.cpp
#include "kernel_operator.h"
#include <cstdint>

using namespace AscendC;

constexpr int32_t MAX_C = 512;
constexpr int32_t MAX_KP1 = 12;   // supports radius <= 5 (K <= 11, K+1 <= 12)
constexpr int32_t MAX_OUT = 512;  // 4 * 11 * 11 = 484 <= 512

__aicore__ inline int32_t fast_floor(float x) {
    int32_t i = static_cast<int32_t>(x);
    return (x < static_cast<float>(i)) ? (i - 1) : i;
}

class Raft4dCostVolumeCorrKernel {
public:
    __aicore__ inline Raft4dCostVolumeCorrKernel() {}

    __aicore__ inline void Init(
        GM_ADDR fmap1, GM_ADDR f2_0, GM_ADDR f2_1, GM_ADDR f2_2, GM_ADDR f2_3,
        GM_ADDR coords, GM_ADDR corr,
        int32_t B, int32_t H, int32_t W, int32_t C, int32_t radius, float inv_sqrt_c) {
        this->B = B;
        this->H = H;
        this->W = W;
        this->C = C;
        this->radius = radius;
        this->invSqrtC = inv_sqrt_c;
        this->K = 2 * radius + 1;
        this->P = K * K;
        this->Kp1 = K + 1;
        this->cPad = ((C + 7) / 8) * 8;

        int64_t npix = static_cast<int64_t>(B) * H * W;
        f1Gm.SetGlobalBuffer((__gm__ float*)fmap1, npix * C);
        f2Gm[0].SetGlobalBuffer((__gm__ float*)f2_0, static_cast<int64_t>(B) * H * W * C);
        f2Gm[1].SetGlobalBuffer((__gm__ float*)f2_1, static_cast<int64_t>(B) * (H >> 1) * (W >> 1) * C);
        f2Gm[2].SetGlobalBuffer((__gm__ float*)f2_2, static_cast<int64_t>(B) * (H >> 2) * (W >> 2) * C);
        f2Gm[3].SetGlobalBuffer((__gm__ float*)f2_3, static_cast<int64_t>(B) * (H >> 3) * (W >> 3) * C);
        coordGm.SetGlobalBuffer((__gm__ float*)coords, npix * 2);
        corrGm.SetGlobalBuffer((__gm__ float*)corr, npix * 4 * P);

        pipe.InitBuffer(f1Buf, MAX_C * sizeof(float));
        pipe.InitBuffer(f1RepBuf, MAX_KP1 * MAX_C * sizeof(float));
        pipe.InitBuffer(f2RowBuf, MAX_KP1 * MAX_C * sizeof(float));
        pipe.InitBuffer(prodBuf, MAX_KP1 * MAX_C * sizeof(float));
        pipe.InitBuffer(workBuf, MAX_C * sizeof(float));
        pipe.InitBuffer(dotBuf, MAX_KP1 * 8 * sizeof(float));
        pipe.InitBuffer(coordBuf, 8 * sizeof(float));
        pipe.InitBuffer(outBuf, MAX_OUT * sizeof(float));
    }

    __aicore__ inline void Process() {
        int64_t coreIdx = GetBlockIdx();
        int64_t coreNum = GetBlockNum();
        int64_t totalPix = static_cast<int64_t>(B) * H * W;

        LocalTensor<float> f1 = f1Buf.Get<float>();
        LocalTensor<float> f1Rep = f1RepBuf.Get<float>();
        LocalTensor<float> f2Row = f2RowBuf.Get<float>();
        LocalTensor<float> prod = prodBuf.Get<float>();
        LocalTensor<float> work = workBuf.Get<float>();
        LocalTensor<float> dotOut = dotBuf.Get<float>();
        LocalTensor<float> coordLoc = coordBuf.Get<float>();
        LocalTensor<float> outLoc = outBuf.Get<float>();

        int32_t Hs[4] = {H, H >> 1, H >> 2, H >> 3};
        int32_t Ws[4] = {W, W >> 1, W >> 2, W >> 3};
        float scales[4] = {1.0f, 0.5f, 0.25f, 0.125f};

        DataCopyPadExtParams<float> padF32{false, 0, 0, 0};
        DataCopyExtParams f1Cp{1, static_cast<uint32_t>(C * sizeof(float)), 0, 0, 0};
        DataCopyExtParams cCp{1, static_cast<uint32_t>(2 * sizeof(float)), 0, 0, 0};
        DataCopyExtParams outCp{1, static_cast<uint32_t>(4 * P * sizeof(float)), 0, 0, 0};

        float grid[MAX_KP1 * MAX_KP1];

        for (int64_t idx = coreIdx; idx < totalPix; idx += coreNum) {
            int32_t b = static_cast<int32_t>(idx / (static_cast<int64_t>(H) * W));

            // Load fmap1[idx] and coords[idx]
            DataCopyPad(f1, f1Gm[idx * C], f1Cp, padF32);
            DataCopyPad(coordLoc, coordGm[idx * 2], cCp, padF32);
            PipeBarrier<PIPE_ALL>();

            float cx0 = coordLoc.GetValue(0);
            float cy0 = coordLoc.GetValue(1);

            // Pre-scale fmap1 by 1/sqrt(C) and tile Kp1 times for batched row Mul
            Muls(f1, f1, invSqrtC, cPad);
            PipeBarrier<PIPE_V>();
            for (int32_t ix = 0; ix < Kp1; ++ix) {
                Adds(f1Rep[ix * cPad], f1, 0.0f, cPad);
            }
            PipeBarrier<PIPE_V>();

            for (int32_t lvl = 0; lvl < 4; ++lvl) {
                int32_t Hl = Hs[lvl];
                int32_t Wl = Ws[lvl];
                float cx = cx0 * scales[lvl];
                float cy = cy0 * scales[lvl];
                int32_t fx_i = fast_floor(cx);
                int32_t fy_i = fast_floor(cy);
                float fx = cx - static_cast<float>(fx_i);
                float fy = cy - static_cast<float>(fy_i);
                float w00 = (1.0f - fy) * (1.0f - fx);
                float w01 = (1.0f - fy) * fx;
                float w10 = fy * (1.0f - fx);
                float w11 = fy * fx;

                int32_t x0_base = fx_i - radius;
                int32_t y0_base = fy_i - radius;

                int32_t ix_lo = (x0_base < 0) ? (-x0_base) : 0;
                int32_t ix_hi = Wl - x0_base;
                if (ix_hi > Kp1) ix_hi = Kp1;
                if (ix_lo > Kp1) ix_lo = Kp1;
                int32_t n_valid = ix_hi - ix_lo;

                for (int32_t iy = 0; iy < Kp1; ++iy) {
                    int32_t gy = y0_base + iy;
                    int32_t row_off = iy * Kp1;
                    if (gy < 0 || gy >= Hl || n_valid <= 0) {
                        for (int32_t ix = 0; ix < Kp1; ++ix) grid[row_off + ix] = 0.0f;
                        continue;
                    }

                    int64_t gm_row_base = (static_cast<int64_t>(b) * Hl + gy) * Wl + (x0_base + ix_lo);
                    if (cPad == C) {
                        DataCopyExtParams rowCp{1, static_cast<uint32_t>(n_valid * C * sizeof(float)), 0, 0, 0};
                        DataCopyPad(f2Row[ix_lo * cPad], f2Gm[lvl][gm_row_base * C], rowCp, padF32);
                    } else {
                        for (int32_t ix = ix_lo; ix < ix_hi; ++ix) {
                            int64_t gm_col = (static_cast<int64_t>(b) * Hl + gy) * Wl + (x0_base + ix);
                            DataCopyPad(f2Row[ix * cPad], f2Gm[lvl][gm_col * C], f1Cp, padF32);
                        }
                    }
                    PipeBarrier<PIPE_ALL>();

                    // Vectorized Mul over all valid columns in this row at once
                    Mul(prod[ix_lo * cPad], f1Rep[ix_lo * cPad], f2Row[ix_lo * cPad], n_valid * cPad);
                    PipeBarrier<PIPE_V>();

                    // Reduce each valid column's C floats into dotOut[ix * 8]
                    for (int32_t ix = ix_lo; ix < ix_hi; ++ix) {
                        ReduceSum<float>(dotOut[ix * 8], prod[ix * cPad], work, C);
                    }
                    PipeBarrier<PIPE_ALL>();

                    for (int32_t ix = 0; ix < ix_lo; ++ix) grid[row_off + ix] = 0.0f;
                    for (int32_t ix = ix_lo; ix < ix_hi; ++ix) grid[row_off + ix] = dotOut.GetValue(ix * 8);
                    for (int32_t ix = ix_hi; ix < Kp1; ++ix) grid[row_off + ix] = 0.0f;
                }

                int32_t out_lvl_off = lvl * P;
                for (int32_t dy = 0; dy < K; ++dy) {
                    int32_t r0 = dy * Kp1;
                    int32_t r1 = (dy + 1) * Kp1;
                    int32_t o_row = out_lvl_off + dy * K;
                    for (int32_t dx = 0; dx < K; ++dx) {
                        float v = w00 * grid[r0 + dx]
                                + w01 * grid[r0 + dx + 1]
                                + w10 * grid[r1 + dx]
                                + w11 * grid[r1 + dx + 1];
                        outLoc.SetValue(o_row + dx, v);
                    }
                }
            }

            PipeBarrier<PIPE_ALL>();
            DataCopyPad(corrGm[idx * 4 * P], outLoc, outCp);
            PipeBarrier<PIPE_ALL>();
        }
    }

private:
    TPipe pipe;
    TBuf<TPosition::VECCALC> f1Buf, f1RepBuf, f2RowBuf, prodBuf, workBuf, dotBuf, coordBuf, outBuf;
    GlobalTensor<float> f1Gm, f2Gm[4], coordGm, corrGm;
    int32_t B, H, W, C, radius, K, P, Kp1, cPad;
    float invSqrtC;
};

extern "C" __global__ __aicore__ void raft_4d_cost_volume_corr_kernel(
    GM_ADDR fmap1, GM_ADDR f2_0, GM_ADDR f2_1, GM_ADDR f2_2, GM_ADDR f2_3,
    GM_ADDR coords, GM_ADDR corr,
    int32_t B, int32_t H, int32_t W, int32_t C, int32_t radius, float inv_sqrt_c) {
    Raft4dCostVolumeCorrKernel op;
    op.Init(fmap1, f2_0, f2_1, f2_2, f2_3, coords, corr, B, H, W, C, radius, inv_sqrt_c);
    op.Process();
}

void launch_raft_4d_cost_volume_corr(
    uint32_t blockDim, void* stream,
    void* fmap1, void* f2_0, void* f2_1, void* f2_2, void* f2_3,
    void* coords, void* corr,
    int32_t B, int32_t H, int32_t W, int32_t C, int32_t radius, float inv_sqrt_c) {
    raft_4d_cost_volume_corr_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(fmap1),
        reinterpret_cast<uint8_t*>(f2_0), reinterpret_cast<uint8_t*>(f2_1),
        reinterpret_cast<uint8_t*>(f2_2), reinterpret_cast<uint8_t*>(f2_3),
        reinterpret_cast<uint8_t*>(coords), reinterpret_cast<uint8_t*>(corr),
        B, H, W, C, radius, inv_sqrt_c);
}
KERNEL_EOF

cat << 'SOL_EOF' > solution.py
import torch
import torch_npu
import c2a_ext

def raft_4d_cost_volume_corr(
    fmap1: torch.Tensor,
    fmap2_pyr0: torch.Tensor,
    fmap2_pyr1: torch.Tensor,
    fmap2_pyr2: torch.Tensor,
    fmap2_pyr3: torch.Tensor,
    coords: torch.Tensor,
    radius: int = 4,
) -> torch.Tensor:
    return c2a_ext.raft_4d_cost_volume_corr(
        fmap1.contiguous(),
        fmap2_pyr0.contiguous(),
        fmap2_pyr1.contiguous(),
        fmap2_pyr2.contiguous(),
        fmap2_pyr3.contiguous(),
        coords.contiguous(),
        int(radius),
    )
SOL_EOF

bash build.sh
