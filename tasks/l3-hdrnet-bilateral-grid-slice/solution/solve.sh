#!/usr/bin/env bash
set -euo pipefail
cd /workspace

cat << 'KERNEL_EOF' > csrc/kernel.cpp
#include "kernel_operator.h"
#include <cstdint>

using namespace AscendC;

constexpr int32_t TILE_W = 256;
constexpr int32_t SLICE_MAX_F = 8192; // 32 KB per 2D y-slice [12, D_g, W_g_al] (supports up to 12*16*32 = 6144 floats!)

__aicore__ inline int32_t asc_floor_i32(float x) {
    int32_t i = static_cast<int32_t>(x);
    return (static_cast<float>(i) > x) ? (i - 1) : i;
}

class HdrnetBilateralSliceOracle {
public:
    __aicore__ inline HdrnetBilateralSliceOracle() {}
    __aicore__ inline void Init(
        GM_ADDR grid, GM_ADDR guide, GM_ADDR img, GM_ADDR out,
        int32_t B, int32_t D_g, int32_t H_g, int32_t W_g, int32_t H, int32_t W) {
        this->B = B; this->D_g = D_g; this->H_g = H_g; this->W_g = W_g;
        this->H = H; this->W = W;
        this->HW = static_cast<int64_t>(H) * W;
        this->stride_c = static_cast<int64_t>(D_g) * H_g * W_g;

        gridGm.SetGlobalBuffer((__gm__ float*)grid, static_cast<int64_t>(B) * 12 * stride_c);
        guideGm.SetGlobalBuffer((__gm__ float*)guide, static_cast<int64_t>(B) * HW);
        imgGm.SetGlobalBuffer((__gm__ float*)img, static_cast<int64_t>(B) * 3 * HW);
        outGm.SetGlobalBuffer((__gm__ float*)out, static_cast<int64_t>(B) * 3 * HW);

        // UB budget: 4 * 32 KB (raw0, raw1, blend, tmp) + 20 * 1 KB (tile vecs) = 148 KB (< 192 KB)
        pipe.InitBuffer(raw0Buf,  SLICE_MAX_F * sizeof(float));
        pipe.InitBuffer(raw1Buf,  SLICE_MAX_F * sizeof(float));
        pipe.InitBuffer(blendBuf, SLICE_MAX_F * sizeof(float));
        pipe.InitBuffer(tmpBuf,   SLICE_MAX_F * sizeof(float));
        pipe.InitBuffer(gTileBuf, TILE_W * sizeof(float));
        pipe.InitBuffer(rInBuf,   TILE_W * sizeof(float));
        pipe.InitBuffer(gInBuf,   TILE_W * sizeof(float));
        pipe.InitBuffer(bInBuf,   TILE_W * sizeof(float));
        pipe.InitBuffer(rOutBuf,  TILE_W * sizeof(float));
        pipe.InitBuffer(gOutBuf,  TILE_W * sizeof(float));
        pipe.InitBuffer(bOutBuf,  TILE_W * sizeof(float));
        pipe.InitBuffer(w00Buf,   TILE_W * sizeof(float));
        pipe.InitBuffer(w01Buf,   TILE_W * sizeof(float));
        pipe.InitBuffer(w10Buf,   TILE_W * sizeof(float));
        pipe.InitBuffer(w11Buf,   TILE_W * sizeof(float));
        pipe.InitBuffer(o00Buf,   TILE_W * sizeof(uint32_t));
        pipe.InitBuffer(o01Buf,   TILE_W * sizeof(uint32_t));
        pipe.InitBuffer(o10Buf,   TILE_W * sizeof(uint32_t));
        pipe.InitBuffer(o11Buf,   TILE_W * sizeof(uint32_t));
        pipe.InitBuffer(v0Buf,    TILE_W * sizeof(float));
        pipe.InitBuffer(v1Buf,    TILE_W * sizeof(float));
        pipe.InitBuffer(accChBuf, TILE_W * sizeof(float));
    }

    __aicore__ inline void LoadYSlice(LocalTensor<float>& dst, int32_t b, int32_t yg, int32_t wgAl) {
        DataCopyExtParams wgCp{1, static_cast<uint32_t>(W_g * sizeof(float)), 0, 0, 0};
        DataCopyPadExtParams<float> fPad{false, 0, 0, 0.0f};
        int64_t baseB = static_cast<int64_t>(b) * 12 * stride_c;
        for (int32_t ch = 0; ch < 12; ++ch) {
            int64_t baseCh = baseB + static_cast<int64_t>(ch) * stride_c;
            for (int32_t z = 0; z < D_g; ++z) {
                int64_t gmOff = baseCh + (static_cast<int64_t>(z) * H_g + yg) * W_g;
                int32_t ubOff = (ch * D_g + z) * wgAl;
                DataCopyPad(dst[ubOff], gridGm[gmOff], wgCp, fPad);
            }
        }
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void Process() {
        int32_t coreIdx = GetBlockIdx();
        int32_t coreNum = GetBlockNum();
        int32_t totalRows = B * H;
        // Contiguous block partition of rows per core -> maximum (y0, y1) grid slice reuse!
        int32_t rowsPerCore = (totalRows + coreNum - 1) / coreNum;
        int32_t rStart = coreIdx * rowsPerCore;
        int32_t rEnd = rStart + rowsPerCore;
        if (rEnd > totalRows) rEnd = totalRows;
        if (rStart >= rEnd) return;

        LocalTensor<float> raw0  = raw0Buf.Get<float>();
        LocalTensor<float> raw1  = raw1Buf.Get<float>();
        LocalTensor<float> blend = blendBuf.Get<float>();
        LocalTensor<float> tmp   = tmpBuf.Get<float>();
        LocalTensor<float> gTile = gTileBuf.Get<float>();
        LocalTensor<float> rIn   = rInBuf.Get<float>();
        LocalTensor<float> gIn   = gInBuf.Get<float>();
        LocalTensor<float> bIn   = bInBuf.Get<float>();
        LocalTensor<float> rOut  = rOutBuf.Get<float>();
        LocalTensor<float> gOut  = gOutBuf.Get<float>();
        LocalTensor<float> bOut  = bOutBuf.Get<float>();
        LocalTensor<float> w00   = w00Buf.Get<float>();
        LocalTensor<float> w01   = w01Buf.Get<float>();
        LocalTensor<float> w10   = w10Buf.Get<float>();
        LocalTensor<float> w11   = w11Buf.Get<float>();
        LocalTensor<uint32_t> o00 = o00Buf.Get<uint32_t>();
        LocalTensor<uint32_t> o01 = o01Buf.Get<uint32_t>();
        LocalTensor<uint32_t> o10 = o10Buf.Get<uint32_t>();
        LocalTensor<uint32_t> o11 = o11Buf.Get<uint32_t>();
        LocalTensor<float> v0    = v0Buf.Get<float>();
        LocalTensor<float> v1    = v1Buf.Get<float>();
        LocalTensor<float> accCh = accChBuf.Get<float>();

        int32_t wgAl = ((W_g + 7) / 8) * 8;
        int32_t sliceF = 12 * D_g * wgAl;
        int32_t chStride = D_g * wgAl;

        int32_t cachedB = -1, cachedY0 = -1, cachedY1 = -1;
        float invW = static_cast<float>(W_g) / static_cast<float>(W);
        float invH = static_cast<float>(H_g) / static_cast<float>(H);
        float fDg  = static_cast<float>(D_g);
        DataCopyPadExtParams<float> fPad{false, 0, 0, 0.0f};

        for (int32_t row = rStart; row < rEnd; ++row) {
            int32_t b = row / H;
            int32_t y = row % H;

            float gy = (static_cast<float>(y) + 0.5f) * invH - 0.5f;
            int32_t fy = asc_floor_i32(gy);
            float wy1 = gy - static_cast<float>(fy);
            float wy0 = 1.0f - wy1;
            int32_t y0 = (fy < 0) ? 0 : ((fy >= H_g) ? (H_g - 1) : fy);
            int32_t y1 = (fy + 1 < 0) ? 0 : ((fy + 1 >= H_g) ? (H_g - 1) : (fy + 1));

            if (b != cachedB || y0 != cachedY0) {
                LoadYSlice(raw0, b, y0, wgAl);
                cachedY0 = y0;
            }
            if (b != cachedB || y1 != cachedY1) {
                if (y1 == y0) {
                    DataCopy(raw1, raw0, sliceF);
                    PipeBarrier<PIPE_ALL>();
                } else {
                    LoadYSlice(raw1, b, y1, wgAl);
                }
                cachedY1 = y1;
            }
            cachedB = b;

            // Vector-blend y0 and y1 slices once for the entire output row y!
            Muls(blend, raw0, wy0, sliceF);
            Muls(tmp,   raw1, wy1, sliceF);
            PipeBarrier<PIPE_V>();
            Add(blend, blend, tmp, sliceF);
            PipeBarrier<PIPE_ALL>();

            int64_t gRowOff = static_cast<int64_t>(b) * HW + static_cast<int64_t>(y) * W;
            int64_t rRowOff = (static_cast<int64_t>(b) * 3 + 0) * HW + static_cast<int64_t>(y) * W;
            int64_t gnRowOff= (static_cast<int64_t>(b) * 3 + 1) * HW + static_cast<int64_t>(y) * W;
            int64_t blRowOff= (static_cast<int64_t>(b) * 3 + 2) * HW + static_cast<int64_t>(y) * W;

            for (int32_t x0 = 0; x0 < W; x0 += TILE_W) {
                int32_t curW = (x0 + TILE_W <= W) ? TILE_W : (W - x0);
                DataCopyExtParams tCp{1, static_cast<uint32_t>(curW * sizeof(float)), 0, 0, 0};
                DataCopyPad(gTile, guideGm[gRowOff + x0], tCp, fPad);
                DataCopyPad(rIn,   imgGm[rRowOff + x0],   tCp, fPad);
                DataCopyPad(gIn,   imgGm[gnRowOff + x0],  tCp, fPad);
                DataCopyPad(bIn,   imgGm[blRowOff + x0],  tCp, fPad);
                PipeBarrier<PIPE_ALL>();

                int32_t curWAl = ((curW + 7) / 8) * 8;
                for (int32_t i = 0; i < curW; ++i) {
                    float gx = (static_cast<float>(x0 + i) + 0.5f) * invW - 0.5f;
                    int32_t fx = asc_floor_i32(gx);
                    float wx1 = gx - static_cast<float>(fx);
                    float wx0 = 1.0f - wx1;
                    int32_t xg0 = (fx < 0) ? 0 : ((fx >= W_g) ? (W_g - 1) : fx);
                    int32_t xg1 = (fx + 1 < 0) ? 0 : ((fx + 1 >= W_g) ? (W_g - 1) : (fx + 1));

                    float gv = gTile.GetValue(i);
                    if (gv < 0.0f) gv = 0.0f; else if (gv > 1.0f) gv = 1.0f;
                    float gz = gv * fDg - 0.5f;
                    int32_t fz = asc_floor_i32(gz);
                    float wz1 = gz - static_cast<float>(fz);
                    float wz0 = 1.0f - wz1;
                    int32_t zg0 = (fz < 0) ? 0 : ((fz >= D_g) ? (D_g - 1) : fz);
                    int32_t zg1 = (fz + 1 < 0) ? 0 : ((fz + 1 >= D_g) ? (D_g - 1) : (fz + 1));

                    w00.SetValue(i, wz0 * wx0);
                    w01.SetValue(i, wz0 * wx1);
                    w10.SetValue(i, wz1 * wx0);
                    w11.SetValue(i, wz1 * wx1);

                    o00.SetValue(i, static_cast<uint32_t>((zg0 * wgAl + xg0) * 4));
                    o01.SetValue(i, static_cast<uint32_t>((zg0 * wgAl + xg1) * 4));
                    o10.SetValue(i, static_cast<uint32_t>((zg1 * wgAl + xg0) * 4));
                    o11.SetValue(i, static_cast<uint32_t>((zg1 * wgAl + xg1) * 4));
                }
                for (int32_t i = curW; i < curWAl; ++i) {
                    w00.SetValue(i, 0.0f); w01.SetValue(i, 0.0f);
                    w10.SetValue(i, 0.0f); w11.SetValue(i, 0.0f);
                    o00.SetValue(i, 0u); o01.SetValue(i, 0u);
                    o10.SetValue(i, 0u); o11.SetValue(i, 0u);
                }
                PipeBarrier<PIPE_ALL>();

                // Pure AIV Vector Gather + FMA across all 12 affine channels!
                LocalTensor<float> outs[3] = {rOut, gOut, bOut};
                LocalTensor<float> ins[3]  = {rIn, gIn, bIn};
                for (int32_t oc = 0; oc < 3; ++oc) {
                    for (int32_t k = 0; k < 4; ++k) {
                        int32_t cBase = (oc * 4 + k) * chStride;
                        LocalTensor<float> lut = blend[cBase];
                        Gather(v0, lut, o00, 0u, static_cast<uint32_t>(curWAl));
                        Gather(v1, lut, o01, 0u, static_cast<uint32_t>(curWAl));
                        PipeBarrier<PIPE_V>();
                        Mul(accCh, v0, w00, curWAl);
                        Mul(v1, v1, w01, curWAl);
                        PipeBarrier<PIPE_V>();
                        Add(accCh, accCh, v1, curWAl);
                        Gather(v0, lut, o10, 0u, static_cast<uint32_t>(curWAl));
                        Gather(v1, lut, o11, 0u, static_cast<uint32_t>(curWAl));
                        PipeBarrier<PIPE_V>();
                        Mul(v0, v0, w10, curWAl);
                        Mul(v1, v1, w11, curWAl);
                        PipeBarrier<PIPE_V>();
                        Add(accCh, accCh, v0, curWAl);
                        PipeBarrier<PIPE_V>();
                        Add(accCh, accCh, v1, curWAl);
                        PipeBarrier<PIPE_V>();
                        if (k == 0) {
                            Mul(outs[oc], accCh, ins[0], curWAl);
                        } else if (k < 3) {
                            Mul(v0, accCh, ins[k], curWAl);
                            PipeBarrier<PIPE_V>();
                            Add(outs[oc], outs[oc], v0, curWAl);
                        } else {
                            Add(outs[oc], outs[oc], accCh, curWAl);
                        }
                        PipeBarrier<PIPE_V>();
                    }
                }

                PipeBarrier<PIPE_ALL>();
                DataCopyPad(outGm[rRowOff + x0],  rOut, tCp);
                DataCopyPad(outGm[gnRowOff + x0], gOut, tCp);
                DataCopyPad(outGm[blRowOff + x0], bOut, tCp);
                PipeBarrier<PIPE_ALL>();
            }
        }
    }

private:
    TPipe pipe;
    TBuf<QuePosition::VECCALC> raw0Buf, raw1Buf, blendBuf, tmpBuf;
    TBuf<QuePosition::VECCALC> gTileBuf, rInBuf, gInBuf, bInBuf, rOutBuf, gOutBuf, bOutBuf;
    TBuf<QuePosition::VECCALC> w00Buf, w01Buf, w10Buf, w11Buf, o00Buf, o01Buf, o10Buf, o11Buf, v0Buf, v1Buf, accChBuf;
    GlobalTensor<float> gridGm, guideGm, imgGm, outGm;
    int32_t B, D_g, H_g, W_g, H, W;
    int64_t HW, stride_c;
};

extern "C" __global__ __aicore__ void hdrnet_bilateral_grid_slice_kernel(
    GM_ADDR grid, GM_ADDR guide, GM_ADDR img, GM_ADDR out,
    int32_t B, int32_t D_g, int32_t H_g, int32_t W_g, int32_t H, int32_t W) {
    HdrnetBilateralSliceOracle op;
    op.Init(grid, guide, img, out, B, D_g, H_g, W_g, H, W);
    op.Process();
}

void launch_hdrnet_bilateral_grid_slice(
    uint32_t blockDim, void* stream,
    void* grid, void* guide, void* img, void* out,
    int32_t B, int32_t D_g, int32_t H_g, int32_t W_g, int32_t H, int32_t W) {
    hdrnet_bilateral_grid_slice_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(grid), reinterpret_cast<uint8_t*>(guide),
        reinterpret_cast<uint8_t*>(img), reinterpret_cast<uint8_t*>(out),
        B, D_g, H_g, W_g, H, W);
}
KERNEL_EOF

cat << 'SOL_EOF' > solution.py
import torch
import torch_npu
import c2a_ext

def hdrnet_bilateral_grid_slice(
    grid: torch.Tensor,
    guide: torch.Tensor,
    img: torch.Tensor,
) -> torch.Tensor:
    return c2a_ext.hdrnet_bilateral_grid_slice(
        grid.contiguous(),
        guide.contiguous(),
        img.contiguous(),
    )
SOL_EOF

bash build.sh
