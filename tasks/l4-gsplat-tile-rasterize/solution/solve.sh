#!/usr/bin/env bash
set -euo pipefail
cd /workspace

cat << 'KERNEL_EOF' > csrc/kernel.cpp
#include "kernel_operator.h"
#include <cstdint>

using namespace AscendC;

// Clean Ascend C Oracle baseline: 16x16 tile (256 pixels) vectorized in UB for
// conic evaluation, Exp, and alpha clamping, with simple scalar early-termination
// blending loop in UB (leaving full Compare/Select/Axpy vectorization & Gaussian
// prefetch headroom for agents!).
constexpr int32_t PIX = 256;
constexpr int32_t G_BATCH = 64;
constexpr float ALPHA_THRESH = 1.0f / 255.0f;
constexpr float MAX_ALPHA = 0.99f;
constexpr float TRANS_THRESH = 1e-4f;

class GsplatTileRasterizeOracle {
public:
    __aicore__ inline GsplatTileRasterizeOracle() {}
    __aicore__ inline void Init(
        GM_ADDR means2d, GM_ADDR conics, GM_ADDR colors, GM_ADDR opacities,
        GM_ADDR tile_offsets, GM_ADDR flatten_ids, GM_ADDR background,
        GM_ADDR render_colors, GM_ADDR render_alphas,
        int64_t N, int64_t n_isects, int32_t H, int32_t W, int32_t grid_h, int32_t grid_w) {
        int64_t num_tiles = static_cast<int64_t>(grid_h) * grid_w;
        int64_t n_safe = (N > 0) ? N : 1;
        int64_t is_safe = (n_isects > 0) ? n_isects : 1;
        m2dGm.SetGlobalBuffer((__gm__ float*)means2d, n_safe * 2);
        conGm.SetGlobalBuffer((__gm__ float*)conics, n_safe * 3);
        colGm.SetGlobalBuffer((__gm__ float*)colors, n_safe * 3);
        opaGm.SetGlobalBuffer((__gm__ float*)opacities, n_safe);
        offGm.SetGlobalBuffer((__gm__ int32_t*)tile_offsets, num_tiles + 1);
        idsGm.SetGlobalBuffer((__gm__ int32_t*)flatten_ids, is_safe);
        bgGm.SetGlobalBuffer((__gm__ float*)background, 3);
        rcGm.SetGlobalBuffer((__gm__ float*)render_colors, static_cast<int64_t>(H) * W * 3);
        raGm.SetGlobalBuffer((__gm__ float*)render_alphas, static_cast<int64_t>(H) * W);
        this->H = H; this->W = W; this->gridH = grid_h; this->gridW = grid_w;

        pipe.InitBuffer(bgBuf, 8 * sizeof(float));
        pipe.InitBuffer(offBuf, 8 * sizeof(int32_t));
        pipe.InitBuffer(idsBuf, G_BATCH * sizeof(int32_t));
        pipe.InitBuffer(gBuf0, 8 * sizeof(float));
        pipe.InitBuffer(gBuf1, 8 * sizeof(float));
        pipe.InitBuffer(gBuf2, 8 * sizeof(float));
        pipe.InitBuffer(gBuf3, 8 * sizeof(float));
        pipe.InitBuffer(pxNegBuf, PIX * sizeof(float));
        pipe.InitBuffer(pyNegBuf, PIX * sizeof(float));
        pipe.InitBuffer(dxBuf, PIX * sizeof(float));
        pipe.InitBuffer(dyBuf, PIX * sizeof(float));
        pipe.InitBuffer(t0Buf, PIX * sizeof(float));
        pipe.InitBuffer(t1Buf, PIX * sizeof(float));
        pipe.InitBuffer(sigmaBuf, PIX * sizeof(float));
        pipe.InitBuffer(visBuf, PIX * sizeof(float));
        pipe.InitBuffer(alphaBuf, PIX * sizeof(float));
        pipe.InitBuffer(transBuf, PIX * sizeof(float));
        pipe.InitBuffer(outRBuf, PIX * sizeof(float));
        pipe.InitBuffer(outGBuf, PIX * sizeof(float));
        pipe.InitBuffer(outBBuf, PIX * sizeof(float));
        pipe.InitBuffer(rowRgbBuf, 48 * sizeof(float));
        pipe.InitBuffer(rowAlpBuf, 16 * sizeof(float));
    }

    __aicore__ inline void Process() {
        int64_t coreIdx = GetBlockIdx();
        int64_t coreNum = GetBlockNum();
        int64_t numTiles = static_cast<int64_t>(gridH) * gridW;

        LocalTensor<float> bgL = bgBuf.Get<float>();
        LocalTensor<int32_t> offL = offBuf.Get<int32_t>();
        LocalTensor<int32_t> idsL = idsBuf.Get<int32_t>();
        LocalTensor<float> gM2 = gBuf0.Get<float>();
        LocalTensor<float> gCon = gBuf1.Get<float>();
        LocalTensor<float> gCol = gBuf2.Get<float>();
        LocalTensor<float> gOp = gBuf3.Get<float>();
        LocalTensor<float> pxNeg = pxNegBuf.Get<float>();
        LocalTensor<float> pyNeg = pyNegBuf.Get<float>();
        LocalTensor<float> dx = dxBuf.Get<float>();
        LocalTensor<float> dy = dyBuf.Get<float>();
        LocalTensor<float> t0 = t0Buf.Get<float>();
        LocalTensor<float> t1 = t1Buf.Get<float>();
        LocalTensor<float> sigma = sigmaBuf.Get<float>();
        LocalTensor<float> vis = visBuf.Get<float>();
        LocalTensor<float> alpha = alphaBuf.Get<float>();
        LocalTensor<float> T = transBuf.Get<float>();
        LocalTensor<float> outR = outRBuf.Get<float>();
        LocalTensor<float> outG = outGBuf.Get<float>();
        LocalTensor<float> outB = outBBuf.Get<float>();
        LocalTensor<float> rowRgb = rowRgbBuf.Get<float>();
        LocalTensor<float> rowAlp = rowAlpBuf.Get<float>();

        DataCopyPadExtParams<float> padF{false, 0, 0, 0.0f};
        DataCopyPadExtParams<int32_t> padI{false, 0, 0, 0};
        DataCopyExtParams cpBg{1, 12, 0, 0, 0};
        DataCopyPad(bgL, bgGm, cpBg, padF);
        PipeBarrier<PIPE_ALL>();
        float bgR = bgL.GetValue(0), bgG = bgL.GetValue(1), bgB = bgL.GetValue(2);

        uint8_t done[PIX];
        DataCopyExtParams cpOff{1, 8, 0, 0, 0};
        DataCopyExtParams cp2{1, 8, 0, 0, 0};
        DataCopyExtParams cp3{1, 12, 0, 0, 0};
        DataCopyExtParams cp1{1, 4, 0, 0, 0};

        for (int64_t tileId = coreIdx; tileId < numTiles; tileId += coreNum) {
            int32_t ty = static_cast<int32_t>(tileId / gridW);
            int32_t tx = static_cast<int32_t>(tileId % gridW);

            DataCopyPad(offL, offGm[tileId], cpOff, padI);
            PipeBarrier<PIPE_ALL>();
            int32_t start = offL.GetValue(0);
            int32_t end = offL.GetValue(1);

            int32_t alive = 0;
            for (int32_t ly = 0; ly < 16; ++ly) {
                int32_t py_i = ty * 16 + ly;
                float py_n = -(static_cast<float>(py_i) + 0.5f);
                for (int32_t lx = 0; lx < 16; ++lx) {
                    int32_t px_i = tx * 16 + lx;
                    int32_t p = ly * 16 + lx;
                    pxNeg.SetValue(p, -(static_cast<float>(px_i) + 0.5f));
                    pyNeg.SetValue(p, py_n);
                    if (py_i < H && px_i < W) {
                        done[p] = 0;
                        alive += 1;
                    } else {
                        done[p] = 1;
                    }
                }
            }
            Duplicate(T, 1.0f, PIX);
            Duplicate(outR, 0.0f, PIX);
            Duplicate(outG, 0.0f, PIX);
            Duplicate(outB, 0.0f, PIX);
            PipeBarrier<PIPE_ALL>();

            for (int32_t idx = start; idx < end && alive > 0; idx += G_BATCH) {
                int32_t bCnt = (end - idx < G_BATCH) ? (end - idx) : G_BATCH;
                DataCopyExtParams cpIds{1, static_cast<uint32_t>(bCnt * sizeof(int32_t)), 0, 0, 0};
                DataCopyPad(idsL, idsGm[idx], cpIds, padI);
                PipeBarrier<PIPE_ALL>();

                for (int32_t b = 0; b < bCnt && alive > 0; ++b) {
                    int64_t gid = idsL.GetValue(b);
                    DataCopyPad(gM2, m2dGm[gid * 2], cp2, padF);
                    DataCopyPad(gCon, conGm[gid * 3], cp3, padF);
                    DataCopyPad(gCol, colGm[gid * 3], cp3, padF);
                    DataCopyPad(gOp, opaGm[gid], cp1, padF);
                    PipeBarrier<PIPE_ALL>();

                    float mx = gM2.GetValue(0), my = gM2.GetValue(1);
                    float ca = gCon.GetValue(0), cb = gCon.GetValue(1), cc = gCon.GetValue(2);
                    float cr = gCol.GetValue(0), cg = gCol.GetValue(1), cb_c = gCol.GetValue(2);
                    float opac = gOp.GetValue(0);

                    // Vectorized 256-pixel conic exponent + Exp + alpha clamp
                    Adds(dx, pxNeg, mx, PIX);
                    Adds(dy, pyNeg, my, PIX);
                    PipeBarrier<PIPE_V>();

                    Mul(t0, dx, dx, PIX);
                    Mul(t1, dy, dy, PIX);
                    PipeBarrier<PIPE_V>();
                    Muls(t0, t0, 0.5f * ca, PIX);
                    Muls(t1, t1, 0.5f * cc, PIX);
                    PipeBarrier<PIPE_V>();
                    Add(sigma, t0, t1, PIX);
                    Mul(t0, dx, dy, PIX);
                    PipeBarrier<PIPE_V>();
                    Muls(t0, t0, cb, PIX);
                    PipeBarrier<PIPE_V>();
                    Add(sigma, sigma, t0, PIX);
                    PipeBarrier<PIPE_V>();

                    Maxs(t0, sigma, 0.0f, PIX);
                    PipeBarrier<PIPE_V>();
                    Muls(t0, t0, -1.0f, PIX);
                    PipeBarrier<PIPE_V>();
                    Exp(vis, t0, PIX);
                    PipeBarrier<PIPE_V>();
                    Muls(alpha, vis, opac, PIX);
                    PipeBarrier<PIPE_V>();
                    Mins(alpha, alpha, MAX_ALPHA, PIX);
                    PipeBarrier<PIPE_ALL>();

                    // Per-pixel transmittance update & early saturation
                    for (int32_t p = 0; p < PIX; ++p) {
                        if (done[p]) continue;
                        float sg = sigma.GetValue(p);
                        if (sg < 0.0f) continue;
                        float al = alpha.GetValue(p);
                        if (al < ALPHA_THRESH) continue;
                        float curT = T.GetValue(p);
                        float nextT = curT * (1.0f - al);
                        if (nextT <= TRANS_THRESH) {
                            done[p] = 1;
                            alive -= 1;
                            continue;
                        }
                        float w = al * curT;
                        outR.SetValue(p, outR.GetValue(p) + cr * w);
                        outG.SetValue(p, outG.GetValue(p) + cg * w);
                        outB.SetValue(p, outB.GetValue(p) + cb_c * w);
                        T.SetValue(p, nextT);
                    }
                    PipeBarrier<PIPE_ALL>();
                }
            }

            // Write out valid rows of this 16x16 tile
            int32_t wValid = (tx * 16 + 16 <= W) ? 16 : (W - tx * 16);
            DataCopyExtParams cpRowRgb{1, static_cast<uint32_t>(wValid * 3 * sizeof(float)), 0, 0, 0};
            DataCopyExtParams cpRowAlp{1, static_cast<uint32_t>(wValid * sizeof(float)), 0, 0, 0};
            for (int32_t ly = 0; ly < 16; ++ly) {
                int32_t py_i = ty * 16 + ly;
                if (py_i >= H) break;
                for (int32_t lx = 0; lx < wValid; ++lx) {
                    int32_t p = ly * 16 + lx;
                    float curT = T.GetValue(p);
                    rowRgb.SetValue(lx * 3 + 0, outR.GetValue(p) + curT * bgR);
                    rowRgb.SetValue(lx * 3 + 1, outG.GetValue(p) + curT * bgG);
                    rowRgb.SetValue(lx * 3 + 2, outB.GetValue(p) + curT * bgB);
                    rowAlp.SetValue(lx, 1.0f - curT);
                }
                PipeBarrier<PIPE_ALL>();
                int64_t pOff = static_cast<int64_t>(py_i) * W + tx * 16;
                DataCopyPad(rcGm[pOff * 3], rowRgb, cpRowRgb);
                DataCopyPad(raGm[pOff], rowAlp, cpRowAlp);
                PipeBarrier<PIPE_ALL>();
            }
        }
    }

private:
    TPipe pipe;
    TBuf<TPosition::VECCALC> bgBuf, offBuf, idsBuf, gBuf0, gBuf1, gBuf2, gBuf3;
    TBuf<TPosition::VECCALC> pxNegBuf, pyNegBuf, dxBuf, dyBuf, t0Buf, t1Buf;
    TBuf<TPosition::VECCALC> sigmaBuf, visBuf, alphaBuf, transBuf, outRBuf, outGBuf, outBBuf;
    TBuf<TPosition::VECCALC> rowRgbBuf, rowAlpBuf;
    GlobalTensor<float> m2dGm, conGm, colGm, opaGm, bgGm, rcGm, raGm;
    GlobalTensor<int32_t> offGm, idsGm;
    int32_t H, W, gridH, gridW;
};

extern "C" __global__ __aicore__ void gsplat_tile_rasterize_kernel(
    GM_ADDR means2d, GM_ADDR conics, GM_ADDR colors, GM_ADDR opacities,
    GM_ADDR tile_offsets, GM_ADDR flatten_ids, GM_ADDR background,
    GM_ADDR render_colors, GM_ADDR render_alphas,
    int64_t N, int64_t n_isects, int32_t H, int32_t W, int32_t grid_h, int32_t grid_w) {
    GsplatTileRasterizeOracle op;
    op.Init(means2d, conics, colors, opacities, tile_offsets, flatten_ids, background,
            render_colors, render_alphas, N, n_isects, H, W, grid_h, grid_w);
    op.Process();
}

void launch_gsplat_tile_rasterize(
    uint32_t blockDim, void* stream,
    void* means2d, void* conics, void* colors, void* opacities,
    void* tile_offsets, void* flatten_ids, void* background,
    void* render_colors, void* render_alphas,
    int64_t N, int64_t n_isects, int32_t H, int32_t W, int32_t grid_h, int32_t grid_w) {
    gsplat_tile_rasterize_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(means2d), reinterpret_cast<uint8_t*>(conics),
        reinterpret_cast<uint8_t*>(colors), reinterpret_cast<uint8_t*>(opacities),
        reinterpret_cast<uint8_t*>(tile_offsets), reinterpret_cast<uint8_t*>(flatten_ids),
        reinterpret_cast<uint8_t*>(background), reinterpret_cast<uint8_t*>(render_colors),
        reinterpret_cast<uint8_t*>(render_alphas),
        N, n_isects, H, W, grid_h, grid_w);
}

KERNEL_EOF

cat << 'SOL_EOF' > solution.py
import torch
import torch_npu
import c2a_ext

def gsplat_tile_rasterize(
    means2d: torch.Tensor,
    conics: torch.Tensor,
    colors: torch.Tensor,
    opacities: torch.Tensor,
    tile_offsets: torch.Tensor,
    flatten_ids: torch.Tensor,
    background: torch.Tensor,
    image_height: int,
    image_width: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    return c2a_ext.gsplat_tile_rasterize(
        means2d.contiguous(), conics.contiguous(), colors.contiguous(), opacities.contiguous(),
        tile_offsets.contiguous(), flatten_ids.contiguous(), background.contiguous(),
        int(image_height), int(image_width),
    )

SOL_EOF

bash build.sh
python3 dev_bench.py
