#!/usr/bin/env bash
set -euo pipefail
cd /workspace
mkdir -p csrc

cat << 'KERNEL_EOF' > csrc/kernel.cpp
#include "kernel_operator.h"
#include <cstdint>

using namespace AscendC;

class Rasterize2DGSOracle {
public:
    static constexpr int32_t PIX = 256;
    static constexpr int32_t G_BATCH = 64;

    __aicore__ inline void Init(
        GM_ADDR means2d, GM_ADDR ray_transforms, GM_ADDR colors, GM_ADDR normals,
        GM_ADDR opacities, GM_ADDR tile_offsets, GM_ADDR gauss_ids, GM_ADDR bg,
        GM_ADDR render_rgb, GM_ADDR render_normal, GM_ADDR render_alpha,
        int32_t N, int32_t M, int32_t H, int32_t W, int32_t grid_h, int32_t grid_w) {
        m2Gm.SetGlobalBuffer((__gm__ float*)means2d, (int64_t)N * 2);
        rtGm.SetGlobalBuffer((__gm__ float*)ray_transforms, (int64_t)N * 9);
        colGm.SetGlobalBuffer((__gm__ float*)colors, (int64_t)N * 3);
        nrmGm.SetGlobalBuffer((__gm__ float*)normals, (int64_t)N * 3);
        opGm.SetGlobalBuffer((__gm__ float*)opacities, N);
        offGm.SetGlobalBuffer((__gm__ int32_t*)tile_offsets, (int64_t)grid_h * grid_w + 1);
        idGm.SetGlobalBuffer((__gm__ int32_t*)gauss_ids, M > 0 ? M : 1);
        bgGm.SetGlobalBuffer((__gm__ float*)bg, 3);
        rgbGm.SetGlobalBuffer((__gm__ float*)render_rgb, (int64_t)H * W * 3);
        rnGm.SetGlobalBuffer((__gm__ float*)render_normal, (int64_t)H * W * 3);
        raGm.SetGlobalBuffer((__gm__ float*)render_alpha, (int64_t)H * W);
        this->H = H; this->W = W; this->gridH = grid_h; this->gridW = grid_w;

        pipe.InitBuffer(bgBuf, 8 * sizeof(float));
        pipe.InitBuffer(offBuf, 8 * sizeof(int32_t));
        pipe.InitBuffer(idsBuf, G_BATCH * sizeof(int32_t));
        pipe.InitBuffer(gM2Buf, 8 * sizeof(float));
        pipe.InitBuffer(gRtBuf, 16 * sizeof(float));
        pipe.InitBuffer(gColBuf, 8 * sizeof(float));
        pipe.InitBuffer(gNrmBuf, 8 * sizeof(float));
        pipe.InitBuffer(gOpBuf, 8 * sizeof(float));

        pipe.InitBuffer(pxBuf, PIX * sizeof(float));
        pipe.InitBuffer(pyBuf, PIX * sizeof(float));
        pipe.InitBuffer(t0Buf, PIX * sizeof(float));
        pipe.InitBuffer(t1Buf, PIX * sizeof(float));
        pipe.InitBuffer(rxBuf, PIX * sizeof(float));
        pipe.InitBuffer(ryBuf, PIX * sizeof(float));
        pipe.InitBuffer(rzBuf, PIX * sizeof(float));
        pipe.InitBuffer(gw3Buf, PIX * sizeof(float));
        pipe.InitBuffer(gw2Buf, PIX * sizeof(float));
        pipe.InitBuffer(alpBuf, PIX * sizeof(float));
        pipe.InitBuffer(visBuf, PIX * sizeof(float));
        pipe.InitBuffer(transBuf, PIX * sizeof(float));
        pipe.InitBuffer(outRBuf, PIX * sizeof(float));
        pipe.InitBuffer(outGBuf, PIX * sizeof(float));
        pipe.InitBuffer(outBBuf, PIX * sizeof(float));
        pipe.InitBuffer(outNxBuf, PIX * sizeof(float));
        pipe.InitBuffer(outNyBuf, PIX * sizeof(float));
        pipe.InitBuffer(outNzBuf, PIX * sizeof(float));
        pipe.InitBuffer(row3Buf, 48 * sizeof(float));
        pipe.InitBuffer(row1Buf, 16 * sizeof(float));
    }

    __aicore__ inline void Process() {
        int64_t coreIdx = GetBlockIdx();
        int64_t coreNum = GetBlockNum();
        int64_t numTiles = (int64_t)gridH * gridW;

        LocalTensor<float> bgL = bgBuf.Get<float>();
        LocalTensor<int32_t> offL = offBuf.Get<int32_t>();
        LocalTensor<int32_t> idsL = idsBuf.Get<int32_t>();
        LocalTensor<float> gM2 = gM2Buf.Get<float>();
        LocalTensor<float> gRt = gRtBuf.Get<float>();
        LocalTensor<float> gCol = gColBuf.Get<float>();
        LocalTensor<float> gNrm = gNrmBuf.Get<float>();
        LocalTensor<float> gOp = gOpBuf.Get<float>();

        LocalTensor<float> px = pxBuf.Get<float>();
        LocalTensor<float> py = pyBuf.Get<float>();
        LocalTensor<float> t0 = t0Buf.Get<float>();
        LocalTensor<float> t1 = t1Buf.Get<float>();
        LocalTensor<float> rx = rxBuf.Get<float>();
        LocalTensor<float> ry = ryBuf.Get<float>();
        LocalTensor<float> rz = rzBuf.Get<float>();
        LocalTensor<float> gw3 = gw3Buf.Get<float>();
        LocalTensor<float> gw2 = gw2Buf.Get<float>();
        LocalTensor<float> alpha = alpBuf.Get<float>();
        LocalTensor<float> vis = visBuf.Get<float>();
        LocalTensor<float> T = transBuf.Get<float>();
        LocalTensor<float> outR = outRBuf.Get<float>();
        LocalTensor<float> outG = outGBuf.Get<float>();
        LocalTensor<float> outB = outBBuf.Get<float>();
        LocalTensor<float> outNx = outNxBuf.Get<float>();
        LocalTensor<float> outNy = outNyBuf.Get<float>();
        LocalTensor<float> outNz = outNzBuf.Get<float>();
        LocalTensor<float> row3 = row3Buf.Get<float>();
        LocalTensor<float> row1 = row1Buf.Get<float>();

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
        DataCopyExtParams cp9{1, 36, 0, 0, 0};
        DataCopyExtParams cp1{1, 4, 0, 0, 0};

        for (int64_t tileId = coreIdx; tileId < numTiles; tileId += coreNum) {
            int32_t ty = (int32_t)(tileId / gridW);
            int32_t tx = (int32_t)(tileId % gridW);

            DataCopyPad(offL, offGm[tileId], cpOff, padI);
            PipeBarrier<PIPE_ALL>();
            int32_t start = offL.GetValue(0);
            int32_t end = offL.GetValue(1);

            int32_t alive = 0;
            for (int32_t ly = 0; ly < 16; ++ly) {
                int32_t py_i = ty * 16 + ly;
                float py_f = (float)py_i + 0.5f;
                for (int32_t lx = 0; lx < 16; ++lx) {
                    int32_t px_i = tx * 16 + lx;
                    int32_t p = ly * 16 + lx;
                    px.SetValue(p, (float)px_i + 0.5f);
                    py.SetValue(p, py_f);
                    if (py_i < H && px_i < W) {
                        done[p] = 0;
                        ++alive;
                    } else {
                        done[p] = 1;
                    }
                }
            }
            Duplicate(T, 1.0f, PIX);
            Duplicate(outR, 0.0f, PIX);
            Duplicate(outG, 0.0f, PIX);
            Duplicate(outB, 0.0f, PIX);
            Duplicate(outNx, 0.0f, PIX);
            Duplicate(outNy, 0.0f, PIX);
            Duplicate(outNz, 0.0f, PIX);
            PipeBarrier<PIPE_ALL>();

            for (int32_t b = start; b < end && alive > 0; b += G_BATCH) {
                int32_t curB = (end - b) < G_BATCH ? (end - b) : G_BATCH;
                DataCopyExtParams cpIds{1, (uint32_t)(curB * 4), 0, 0, 0};
                DataCopyPad(idsL, idGm[b], cpIds, padI);
                PipeBarrier<PIPE_ALL>();

                for (int32_t t = 0; t < curB && alive > 0; ++t) {
                    int32_t g = idsL.GetValue(t);
                    DataCopyPad(gM2, m2Gm[(int64_t)g * 2], cp2, padF);
                    DataCopyPad(gRt, rtGm[(int64_t)g * 9], cp9, padF);
                    DataCopyPad(gCol, colGm[(int64_t)g * 3], cp3, padF);
                    DataCopyPad(gNrm, nrmGm[(int64_t)g * 3], cp3, padF);
                    DataCopyPad(gOp, opGm[g], cp1, padF);
                    PipeBarrier<PIPE_ALL>();

                    float mx = gM2.GetValue(0), my = gM2.GetValue(1);
                    float u0 = gRt.GetValue(0), u1 = gRt.GetValue(1), u2 = gRt.GetValue(2);
                    float v0 = gRt.GetValue(3), v1 = gRt.GetValue(4), v2 = gRt.GetValue(5);
                    float w0 = gRt.GetValue(6), w1 = gRt.GetValue(7), w2 = gRt.GetValue(8);
                    float opac = gOp.GetValue(0);

                    // Algebraic ray-plane cross product: (px*tw - tu) x (py*tw - tv) = px*a + py*b + c
                    float ax = v1 * w2 - v2 * w1, ay = v2 * w0 - v0 * w2, az = v0 * w1 - v1 * w0;
                    float bx = w1 * u2 - w2 * u1, by = w2 * u0 - w0 * u2, bz = w0 * u1 - w1 * u0;
                    float cx = u1 * v2 - u2 * v1, cy = u2 * v0 - u0 * v2, cz = u0 * v1 - u1 * v0;

                    // rx = px*ax + py*bx + cx
                    Muls(t0, px, ax, PIX); Muls(t1, py, bx, PIX);
                    PipeBarrier<PIPE_V>();
                    Add(rx, t0, t1, PIX);
                    PipeBarrier<PIPE_V>();
                    Adds(rx, rx, cx, PIX);
                    // ry = px*ay + py*by + cy
                    Muls(t0, px, ay, PIX); Muls(t1, py, by, PIX);
                    PipeBarrier<PIPE_V>();
                    Add(ry, t0, t1, PIX);
                    PipeBarrier<PIPE_V>();
                    Adds(ry, ry, cy, PIX);
                    // rz = px*az + py*bz + cz
                    Muls(t0, px, az, PIX); Muls(t1, py, bz, PIX);
                    PipeBarrier<PIPE_V>();
                    Add(rz, t0, t1, PIX);
                    PipeBarrier<PIPE_V>();
                    Adds(rz, rz, cz, PIX);
                    PipeBarrier<PIPE_V>();

                    // gw3 = (rx^2 + ry^2) / max(rz^2, 1e-12)
                    Mul(t0, rx, rx, PIX);
                    Mul(t1, ry, ry, PIX);
                    PipeBarrier<PIPE_V>();
                    Add(gw3, t0, t1, PIX);
                    Mul(t0, rz, rz, PIX);
                    PipeBarrier<PIPE_V>();
                    Maxs(t0, t0, 1e-12f, PIX);
                    PipeBarrier<PIPE_V>();
                    Div(gw3, gw3, t0, PIX);

                    // gw2 = 2.0 * ((px - mx)^2 + (py - my)^2)
                    Adds(t0, px, -mx, PIX);
                    Adds(t1, py, -my, PIX);
                    PipeBarrier<PIPE_V>();
                    Mul(t0, t0, t0, PIX);
                    Mul(t1, t1, t1, PIX);
                    PipeBarrier<PIPE_V>();
                    Add(gw2, t0, t1, PIX);
                    PipeBarrier<PIPE_V>();
                    Muls(gw2, gw2, 2.0f, PIX);
                    PipeBarrier<PIPE_V>();

                    // sigma = 0.5 * min(gw3, gw2), alpha = min(0.999, opac * exp(-sigma))
                    Min(t0, gw3, gw2, PIX);
                    PipeBarrier<PIPE_V>();
                    Muls(t0, t0, -0.5f, PIX);
                    PipeBarrier<PIPE_V>();
                    Exp(alpha, t0, PIX);
                    PipeBarrier<PIPE_V>();
                    Muls(alpha, alpha, opac, PIX);
                    PipeBarrier<PIPE_V>();
                    Mins(alpha, alpha, 0.999f, PIX);
                    Abs(rz, rz, PIX);
                    PipeBarrier<PIPE_ALL>();

                    int32_t anyHit = 0;
                    for (int32_t p = 0; p < PIX; ++p) {
                        if (done[p]) {
                            vis.SetValue(p, 0.0f);
                            continue;
                        }
                        float azv = rz.GetValue(p);
                        float av = alpha.GetValue(p);
                        if (azv <= 1e-6f || av < (1.0f / 255.0f)) {
                            vis.SetValue(p, 0.0f);
                            continue;
                        }
                        float tv = T.GetValue(p);
                        float nT = tv * (1.0f - av);
                        if (nT <= 1e-4f) {
                            done[p] = 1;
                            --alive;
                            vis.SetValue(p, 0.0f);
                            continue;
                        }
                        vis.SetValue(p, av * tv);
                        T.SetValue(p, nT);
                        anyHit = 1;
                    }
                    if (anyHit) {
                        PipeBarrier<PIPE_ALL>();
                        Axpy(outR, vis, gCol.GetValue(0), PIX);
                        Axpy(outG, vis, gCol.GetValue(1), PIX);
                        Axpy(outB, vis, gCol.GetValue(2), PIX);
                        Axpy(outNx, vis, gNrm.GetValue(0), PIX);
                        Axpy(outNy, vis, gNrm.GetValue(1), PIX);
                        Axpy(outNz, vis, gNrm.GetValue(2), PIX);
                        PipeBarrier<PIPE_V>();
                    }
                }
            }

            // Finalize: outRGB += T * bg, outAlpha = 1 - T
            Axpy(outR, T, bgR, PIX);
            Axpy(outG, T, bgG, PIX);
            Axpy(outB, T, bgB, PIX);
            Muls(t0, T, -1.0f, PIX);
            PipeBarrier<PIPE_V>();
            Adds(t0, t0, 1.0f, PIX);
            PipeBarrier<PIPE_ALL>();

            int32_t xStart = tx * 16;
            int32_t wValid = (W - xStart) < 16 ? (W - xStart) : 16;
            DataCopyExtParams cpRow3{1, (uint32_t)(wValid * 3 * 4), 0, 0, 0};
            DataCopyExtParams cpRow1{1, (uint32_t)(wValid * 4), 0, 0, 0};

            for (int32_t ly = 0; ly < 16; ++ly) {
                int32_t py_i = ty * 16 + ly;
                if (py_i >= H) break;
                int32_t baseP = ly * 16;
                for (int32_t lx = 0; lx < wValid; ++lx) {
                    row3.SetValue(lx * 3 + 0, outR.GetValue(baseP + lx));
                    row3.SetValue(lx * 3 + 1, outG.GetValue(baseP + lx));
                    row3.SetValue(lx * 3 + 2, outB.GetValue(baseP + lx));
                    row1.SetValue(lx, t0.GetValue(baseP + lx));
                }
                PipeBarrier<PIPE_ALL>();
                int64_t pixOff = (int64_t)py_i * W + xStart;
                DataCopyPad(rgbGm[pixOff * 3], row3, cpRow3);
                DataCopyPad(raGm[pixOff], row1, cpRow1);
                PipeBarrier<PIPE_ALL>();

                for (int32_t lx = 0; lx < wValid; ++lx) {
                    row3.SetValue(lx * 3 + 0, outNx.GetValue(baseP + lx));
                    row3.SetValue(lx * 3 + 1, outNy.GetValue(baseP + lx));
                    row3.SetValue(lx * 3 + 2, outNz.GetValue(baseP + lx));
                }
                PipeBarrier<PIPE_ALL>();
                DataCopyPad(rnGm[pixOff * 3], row3, cpRow3);
                PipeBarrier<PIPE_ALL>();
            }
        }
    }

private:
    TPipe pipe;
    TBuf<TPosition::VECCALC> bgBuf, offBuf, idsBuf, gM2Buf, gRtBuf, gColBuf, gNrmBuf, gOpBuf;
    TBuf<TPosition::VECCALC> pxBuf, pyBuf, t0Buf, t1Buf, rxBuf, ryBuf, rzBuf, gw3Buf, gw2Buf, alpBuf, visBuf, transBuf;
    TBuf<TPosition::VECCALC> outRBuf, outGBuf, outBBuf, outNxBuf, outNyBuf, outNzBuf, row3Buf, row1Buf;
    GlobalTensor<float> m2Gm, rtGm, colGm, nrmGm, opGm, bgGm, rgbGm, rnGm, raGm;
    GlobalTensor<int32_t> offGm, idGm;
    int32_t H, W, gridH, gridW;
};

extern "C" __global__ __aicore__ void rasterize_2dgs_kernel(
    GM_ADDR means2d, GM_ADDR ray_transforms, GM_ADDR colors, GM_ADDR normals,
    GM_ADDR opacities, GM_ADDR tile_offsets, GM_ADDR gauss_ids, GM_ADDR bg,
    GM_ADDR render_rgb, GM_ADDR render_normal, GM_ADDR render_alpha,
    int32_t N, int32_t M, int32_t H, int32_t W, int32_t grid_h, int32_t grid_w) {
    Rasterize2DGSOracle op;
    op.Init(means2d, ray_transforms, colors, normals, opacities, tile_offsets, gauss_ids, bg,
            render_rgb, render_normal, render_alpha, N, M, H, W, grid_h, grid_w);
    op.Process();
}

void launch_rasterize_2dgs(
    uint32_t blockDim, void* stream,
    void* means2d, void* ray_transforms, void* colors, void* normals,
    void* opacities, void* tile_offsets, void* gauss_ids, void* bg,
    void* render_rgb, void* render_normal, void* render_alpha,
    int32_t N, int32_t M, int32_t H, int32_t W, int32_t grid_h, int32_t grid_w) {
    rasterize_2dgs_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(means2d), reinterpret_cast<uint8_t*>(ray_transforms),
        reinterpret_cast<uint8_t*>(colors), reinterpret_cast<uint8_t*>(normals),
        reinterpret_cast<uint8_t*>(opacities), reinterpret_cast<uint8_t*>(tile_offsets),
        reinterpret_cast<uint8_t*>(gauss_ids), reinterpret_cast<uint8_t*>(bg),
        reinterpret_cast<uint8_t*>(render_rgb), reinterpret_cast<uint8_t*>(render_normal),
        reinterpret_cast<uint8_t*>(render_alpha), N, M, H, W, grid_h, grid_w);
}
KERNEL_EOF

cat << 'BIND_EOF' > csrc/binding.cpp
#include <pybind11/pybind11.h>
#include <torch/extension.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include <cstdint>
#include <tuple>

void launch_rasterize_2dgs(
    uint32_t blockDim, void* stream,
    void* means2d, void* ray_transforms, void* colors, void* normals,
    void* opacities, void* tile_offsets, void* gauss_ids, void* bg,
    void* render_rgb, void* render_normal, void* render_alpha,
    int32_t N, int32_t M, int32_t H, int32_t W, int32_t grid_h, int32_t grid_w);

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> gsplat_2dgs_forward(
    torch::Tensor means2d, torch::Tensor ray_transforms,
    torch::Tensor colors, torch::Tensor normals, torch::Tensor opacities,
    torch::Tensor tile_offsets, torch::Tensor gauss_ids, torch::Tensor bg,
    int64_t H, int64_t W) {
    means2d = means2d.contiguous();
    ray_transforms = ray_transforms.contiguous();
    colors = colors.contiguous();
    normals = normals.contiguous();
    opacities = opacities.contiguous();
    tile_offsets = tile_offsets.contiguous();
    gauss_ids = gauss_ids.contiguous();
    bg = bg.contiguous();

    auto opts = means2d.options().dtype(at::ScalarType::Float);
    auto rgb = torch::empty({H, W, 3}, opts);
    auto nrm = torch::empty({H, W, 3}, opts);
    auto alp = torch::empty({H, W}, opts);

    int32_t N = (int32_t)means2d.size(0);
    int32_t M = (int32_t)gauss_ids.size(0);
    int32_t grid_h = ((int32_t)H + 15) / 16;
    int32_t grid_w = ((int32_t)W + 15) / 16;
    int32_t num_tiles = grid_h * grid_w;
    uint32_t blk = (uint32_t)std::min<int32_t>(num_tiles, 40);
    if (blk == 0) return {rgb, nrm, alp};

    // Guard dummy pointer when M == 0 or N == 0
    auto dummy_f = torch::zeros({9}, opts);
    auto dummy_i = torch::zeros({1}, tile_offsets.options());
    void* p_m2 = N > 0 ? means2d.data_ptr() : dummy_f.data_ptr();
    void* p_rt = N > 0 ? ray_transforms.data_ptr() : dummy_f.data_ptr();
    void* p_col = N > 0 ? colors.data_ptr() : dummy_f.data_ptr();
    void* p_nrm = N > 0 ? normals.data_ptr() : dummy_f.data_ptr();
    void* p_op = N > 0 ? opacities.data_ptr() : dummy_f.data_ptr();
    void* p_ids = M > 0 ? gauss_ids.data_ptr() : dummy_i.data_ptr();

    auto stream = c10_npu::getCurrentNPUStream().stream();
    launch_rasterize_2dgs(
        blk, stream, p_m2, p_rt, p_col, p_nrm, p_op,
        tile_offsets.data_ptr(), p_ids, bg.data_ptr(),
        rgb.data_ptr(), nrm.data_ptr(), alp.data_ptr(),
        N > 0 ? N : 1, M > 0 ? M : 1, (int32_t)H, (int32_t)W, grid_h, grid_w);
    return {rgb, nrm, alp};
}

PYBIND11_MODULE(c2a_ext, m) {
    m.def("gsplat_2dgs_forward", &gsplat_2dgs_forward, "Ascend C 2DGS Surfel Tile Rasterizer");
}
BIND_EOF

cat << 'SOL_EOF' > solution.py
import torch
import torch_npu  # noqa: F401
import c2a_ext

def gsplat_2dgs_surfel_rasterize(
    means2d: torch.Tensor,
    ray_transforms: torch.Tensor,
    colors: torch.Tensor,
    normals: torch.Tensor,
    opacities: torch.Tensor,
    tile_offsets: torch.Tensor,
    gauss_ids: torch.Tensor,
    bg: torch.Tensor,
    H: int,
    W: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return c2a_ext.gsplat_2dgs_forward(
        means2d, ray_transforms, colors, normals, opacities,
        tile_offsets, gauss_ids, bg, int(H), int(W)
    )
SOL_EOF

bash build.sh
python3 dev_bench.py
