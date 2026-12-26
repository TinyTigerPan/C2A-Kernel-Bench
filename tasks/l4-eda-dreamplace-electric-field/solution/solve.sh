#!/usr/bin/env bash
set -euo pipefail
cat <<'EOF' > /workspace/csrc/kernel.cpp
#include "kernel_operator.h"
#include <cstdint>

using namespace AscendC;

constexpr int32_t MAX_NET_TILE = 256;
constexpr int32_t MAX_PIN_TILE = 1024;
constexpr int32_t CELL_TILE = 1024;
constexpr int32_t MAX_DMAP_TILE = 2048; // up to 16 rows x 128 cols or 8 rows x 256 cols

class DreamplaceWaOp {
public:
    __aicore__ inline void Init(
        GM_ADDR pin_x, GM_ADDR pin_y, GM_ADDR net_ptr, GM_ADDR net_weight,
        GM_ADDR grad_x, GM_ADDR grad_y,
        int32_t N_nets_, int32_t P_, float inv_g_) {
        N_nets = N_nets_; P = P_; inv_g = inv_g_;
        pxGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(pin_x), static_cast<uint64_t>(P));
        pyGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(pin_y), static_cast<uint64_t>(P));
        ptrGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(net_ptr), static_cast<uint64_t>(N_nets) + 1);
        wGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(net_weight), static_cast<uint64_t>(N_nets));
        gxGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(grad_x), static_cast<uint64_t>(P));
        gyGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(grad_y), static_cast<uint64_t>(P));

        pipe.InitBuffer(ptrBuf, (MAX_NET_TILE + 8) * sizeof(int32_t));
        pipe.InitBuffer(wNetBuf, MAX_NET_TILE * sizeof(float));
        pipe.InitBuffer(coordBuf, MAX_PIN_TILE * sizeof(float));
        pipe.InitBuffer(cmaxBuf, MAX_PIN_TILE * sizeof(float));
        pipe.InitBuffer(cminBuf, MAX_PIN_TILE * sizeof(float));
        pipe.InitBuffer(epBuf, MAX_PIN_TILE * sizeof(float));
        pipe.InitBuffer(emBuf, MAX_PIN_TILE * sizeof(float));
        pipe.InitBuffer(xepBuf, MAX_PIN_TILE * sizeof(float));
        pipe.InitBuffer(xemBuf, MAX_PIN_TILE * sizeof(float));
        pipe.InitBuffer(invSpBuf, MAX_PIN_TILE * sizeof(float));
        pipe.InitBuffer(apBuf, MAX_PIN_TILE * sizeof(float));
        pipe.InitBuffer(invSmBuf, MAX_PIN_TILE * sizeof(float));
        pipe.InitBuffer(bmBuf, MAX_PIN_TILE * sizeof(float));
        pipe.InitBuffer(wPinBuf, MAX_PIN_TILE * sizeof(float));
        pipe.InitBuffer(t0Buf, MAX_PIN_TILE * sizeof(float));
        pipe.InitBuffer(t1Buf, MAX_PIN_TILE * sizeof(float));
    }

    __aicore__ inline void ComputeAxis(
        GlobalTensor<float>& inGm, GlobalTensor<float>& outGm,
        LocalTensor<int32_t>& ptrUb, LocalTensor<float>& wNetUb,
        int32_t localNet0, int32_t localNetCount, int32_t pStart, int32_t curP) {
        int32_t vecP = ((curP + 7) / 8) * 8;
        LocalTensor<float> coord = coordBuf.Get<float>();
        LocalTensor<float> cmaxPin = cmaxBuf.Get<float>();
        LocalTensor<float> cminPin = cminBuf.Get<float>();
        LocalTensor<float> ep = epBuf.Get<float>();
        LocalTensor<float> em = emBuf.Get<float>();
        LocalTensor<float> xep = xepBuf.Get<float>();
        LocalTensor<float> xem = xemBuf.Get<float>();
        LocalTensor<float> invSpPin = invSpBuf.Get<float>();
        LocalTensor<float> apPin = apBuf.Get<float>();
        LocalTensor<float> invSmPin = invSmBuf.Get<float>();
        LocalTensor<float> bmPin = bmBuf.Get<float>();
        LocalTensor<float> wPin = wPinBuf.Get<float>();
        LocalTensor<float> t0 = t0Buf.Get<float>();
        LocalTensor<float> t1 = t1Buf.Get<float>();

        DataCopyExtParams cpP{1, static_cast<uint32_t>(curP * sizeof(float)), 0, 0, 0};
        DataCopyPadExtParams<float> padZ{false, 0, 0, 0.0f};
        DataCopyPad(coord, inGm[pStart], cpP, padZ);
        PipeBarrier<PIPE_ALL>();

        for (int32_t i = 0; i < localNetCount; ++i) {
            int32_t s = ptrUb.GetValue(localNet0 + i) - pStart;
            int32_t e = ptrUb.GetValue(localNet0 + i + 1) - pStart;
            if (e <= s) continue;
            float mx = coord.GetValue(s);
            float mn = mx;
            for (int32_t p = s + 1; p < e; ++p) {
                float v = coord.GetValue(p);
                if (v > mx) mx = v;
                if (v < mn) mn = v;
            }
            for (int32_t p = s; p < e; ++p) {
                cmaxPin.SetValue(p, mx);
                cminPin.SetValue(p, mn);
            }
        }
        for (int32_t p = curP; p < vecP; ++p) {
            coord.SetValue(p, 0.0f);
            cmaxPin.SetValue(p, 0.0f);
            cminPin.SetValue(p, 0.0f);
        }
        PipeBarrier<PIPE_ALL>();

        Sub(t0, coord, cmaxPin, vecP);
        Sub(t1, cminPin, coord, vecP);
        PipeBarrier<PIPE_V>();
        Muls(t0, t0, inv_g, vecP);
        Muls(t1, t1, inv_g, vecP);
        PipeBarrier<PIPE_V>();
        Exp(ep, t0, vecP);
        Exp(em, t1, vecP);
        PipeBarrier<PIPE_V>();
        Mul(xep, coord, ep, vecP);
        Mul(xem, coord, em, vecP);
        PipeBarrier<PIPE_ALL>();

        for (int32_t i = 0; i < localNetCount; ++i) {
            int32_t s = ptrUb.GetValue(localNet0 + i) - pStart;
            int32_t e = ptrUb.GetValue(localNet0 + i + 1) - pStart;
            int32_t deg = e - s;
            if (deg <= 0) continue;
            if (deg == 1) {
                invSpPin.SetValue(s, 0.0f); apPin.SetValue(s, 0.0f);
                invSmPin.SetValue(s, 0.0f); bmPin.SetValue(s, 0.0f);
                wPin.SetValue(s, 0.0f);
                continue;
            }
            float sp = 0.0f, xp = 0.0f, sm = 0.0f, xm = 0.0f;
            for (int32_t p = s; p < e; ++p) {
                sp += ep.GetValue(p);
                xp += xep.GetValue(p);
                sm += em.GetValue(p);
                xm += xem.GetValue(p);
            }
            float invSp = 1.0f / sp;
            float ap = xp * invSp;
            float invSm = 1.0f / sm;
            float bm = xm * invSm;
            float w = wNetUb.GetValue(localNet0 + i);
            for (int32_t p = s; p < e; ++p) {
                invSpPin.SetValue(p, invSp);
                apPin.SetValue(p, ap);
                invSmPin.SetValue(p, invSm);
                bmPin.SetValue(p, bm);
                wPin.SetValue(p, w);
            }
        }
        PipeBarrier<PIPE_ALL>();

        Sub(t0, coord, apPin, vecP);
        Sub(t1, coord, bmPin, vecP);
        PipeBarrier<PIPE_V>();
        Muls(t0, t0, inv_g, vecP);
        Muls(t1, t1, -inv_g, vecP);
        PipeBarrier<PIPE_V>();
        Adds(t0, t0, 1.0f, vecP);
        Adds(t1, t1, 1.0f, vecP);
        PipeBarrier<PIPE_V>();
        Mul(t0, t0, ep, vecP);
        Mul(t1, t1, em, vecP);
        PipeBarrier<PIPE_V>();
        Mul(t0, t0, invSpPin, vecP);
        Mul(t1, t1, invSmPin, vecP);
        PipeBarrier<PIPE_V>();
        Sub(t0, t0, t1, vecP);
        PipeBarrier<PIPE_V>();
        Mul(t0, t0, wPin, vecP);
        PipeBarrier<PIPE_ALL>();

        DataCopyPad(outGm[pStart], t0, cpP);
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void Process() {
        int32_t coreIdx = GetBlockIdx();
        int32_t coreNum = GetBlockNum();
        int32_t perCore = (N_nets + coreNum - 1) / coreNum;
        int32_t netStart = coreIdx * perCore;
        int32_t netEnd = netStart + perCore;
        if (netEnd > N_nets) netEnd = N_nets;
        if (netStart >= netEnd) return;

        LocalTensor<int32_t> ptrUb = ptrBuf.Get<int32_t>();
        LocalTensor<float> wNetUb = wNetBuf.Get<float>();
        DataCopyPadExtParams<int32_t> padI{false, 0, 0, 0};
        DataCopyPadExtParams<float> padF{false, 0, 0, 0.0f};

        for (int32_t nChunk = netStart; nChunk < netEnd; nChunk += MAX_NET_TILE) {
            int32_t chunkN = netEnd - nChunk;
            if (chunkN > MAX_NET_TILE) chunkN = MAX_NET_TILE;
            DataCopyExtParams cpPtr{1, static_cast<uint32_t>((chunkN + 1) * sizeof(int32_t)), 0, 0, 0};
            DataCopyExtParams cpW{1, static_cast<uint32_t>(chunkN * sizeof(float)), 0, 0, 0};
            DataCopyPad(ptrUb, ptrGm[nChunk], cpPtr, padI);
            DataCopyPad(wNetUb, wGm[nChunk], cpW, padF);
            PipeBarrier<PIPE_ALL>();

            int32_t i = 0;
            while (i < chunkN) {
                int32_t pStart = ptrUb.GetValue(i);
                int32_t j = i + 1;
                while (j < chunkN && (ptrUb.GetValue(j + 1) - pStart) <= MAX_PIN_TILE) {
                    ++j;
                }
                int32_t curP = ptrUb.GetValue(j) - pStart;
                if (curP > 0 && curP <= MAX_PIN_TILE) {
                    ComputeAxis(pxGm, gxGm, ptrUb, wNetUb, i, j - i, pStart, curP);
                    ComputeAxis(pyGm, gyGm, ptrUb, wNetUb, i, j - i, pStart, curP);
                }
                i = j;
            }
        }
    }

private:
    TPipe pipe;
    GlobalTensor<float> pxGm, pyGm, wGm, gxGm, gyGm;
    GlobalTensor<int32_t> ptrGm;
    TBuf<TPosition::VECCALC> ptrBuf, wNetBuf, coordBuf, cmaxBuf, cminBuf, epBuf, emBuf, xepBuf, xemBuf;
    TBuf<TPosition::VECCALC> invSpBuf, apBuf, invSmBuf, bmBuf, wPinBuf, t0Buf, t1Buf;
    int32_t N_nets, P;
    float inv_g;
};

class DreamplaceDensityOp {
public:
    __aicore__ inline void Init(
        GM_ADDR cell_x, GM_ADDR cell_y, GM_ADDR cell_w, GM_ADDR cell_h,
        GM_ADDR density_map, int32_t N_cells_, float bin_w_, float bin_h_,
        int32_t nbx_, int32_t nby_) {
        N_cells = N_cells_; bin_w = bin_w_; bin_h = bin_h_;
        inv_bw = 1.0f / bin_w_; inv_bh = 1.0f / bin_h_;
        nbx = nbx_; nby = nby_;
        cxGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(cell_x), static_cast<uint64_t>(N_cells));
        cyGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(cell_y), static_cast<uint64_t>(N_cells));
        cwGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(cell_w), static_cast<uint64_t>(N_cells));
        chGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(cell_h), static_cast<uint64_t>(N_cells));
        dmGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(density_map), static_cast<uint64_t>(nbx) * nby);

        pipe.InitBuffer(cxBuf, CELL_TILE * sizeof(float));
        pipe.InitBuffer(cyBuf, CELL_TILE * sizeof(float));
        pipe.InitBuffer(cwBuf, CELL_TILE * sizeof(float));
        pipe.InitBuffer(chBuf, CELL_TILE * sizeof(float));
        pipe.InitBuffer(x1Buf, CELL_TILE * sizeof(float));
        pipe.InitBuffer(y1Buf, CELL_TILE * sizeof(float));
        pipe.InitBuffer(dmBuf, MAX_DMAP_TILE * sizeof(float));
    }

    __aicore__ inline void Process() {
        int32_t coreIdx = GetBlockIdx();
        int32_t coreNum = GetBlockNum();
        int32_t rowsPerCore = (nby + coreNum - 1) / coreNum;
        int32_t rowStart = coreIdx * rowsPerCore;
        int32_t rowEnd = rowStart + rowsPerCore;
        if (rowEnd > nby) rowEnd = nby;
        if (rowStart >= rowEnd) return;
        LocalTensor<float> cx = cxBuf.Get<float>();
        LocalTensor<float> cy = cyBuf.Get<float>();
        LocalTensor<float> cw = cwBuf.Get<float>();
        LocalTensor<float> ch = chBuf.Get<float>();
        LocalTensor<float> x1 = x1Buf.Get<float>();
        LocalTensor<float> y1 = y1Buf.Get<float>();
        LocalTensor<float> dm = dmBuf.Get<float>();

        DataCopyPadExtParams<float> padZ{false, 0, 0, 0.0f};
        int32_t maxRowsPerTile = (nbx > 0) ? (MAX_DMAP_TILE / nbx) : 1;
        if (maxRowsPerTile < 1) maxRowsPerTile = 1;

        for (int32_t rTileStart = rowStart; rTileStart < rowEnd; rTileStart += maxRowsPerTile) {
            int32_t rTileEnd = rTileStart + maxRowsPerTile;
            if (rTileEnd > rowEnd) rTileEnd = rowEnd;
            int32_t nRows = rTileEnd - rTileStart;
            int32_t dmCount = nRows * nbx;
            int32_t dmVec = ((dmCount + 7) / 8) * 8;

            Duplicate(dm, 0.0f, dmVec);
            PipeBarrier<PIPE_ALL>();

            float yBandLo = static_cast<float>(rTileStart) * bin_h;
            float yBandHi = static_cast<float>(rTileEnd) * bin_h;

            for (int32_t cBase = 0; cBase < N_cells; cBase += CELL_TILE) {
                int32_t curC = N_cells - cBase;
                if (curC > CELL_TILE) curC = CELL_TILE;
                int32_t vecC = ((curC + 7) / 8) * 8;
                DataCopyExtParams cpC{1, static_cast<uint32_t>(curC * sizeof(float)), 0, 0, 0};
                DataCopyPad(cx, cxGm[cBase], cpC, padZ);
                DataCopyPad(cy, cyGm[cBase], cpC, padZ);
                DataCopyPad(cw, cwGm[cBase], cpC, padZ);
                DataCopyPad(ch, chGm[cBase], cpC, padZ);
                PipeBarrier<PIPE_ALL>();

                Add(x1, cx, cw, vecC);
                Add(y1, cy, ch, vecC);
                PipeBarrier<PIPE_ALL>();

                for (int32_t i = 0; i < curC; ++i) {
                    float y0v = cy.GetValue(i);
                    float y1v = y1.GetValue(i);
                    if (y1v <= yBandLo || y0v >= yBandHi) continue;
                    float x0v = cx.GetValue(i);
                    float x1v = x1.GetValue(i);

                    int32_t by0 = (y0v > 0.0f) ? static_cast<int32_t>(y0v * inv_bh) : 0;
                    int32_t by1 = (y1v > 0.0f) ? static_cast<int32_t>(y1v * inv_bh) : 0;
                    if (by0 < rTileStart) by0 = rTileStart;
                    if (by1 >= rTileEnd) by1 = rTileEnd - 1;

                    int32_t bx0 = (x0v > 0.0f) ? static_cast<int32_t>(x0v * inv_bw) : 0;
                    int32_t bx1 = (x1v > 0.0f) ? static_cast<int32_t>(x1v * inv_bw) : 0;
                    if (bx0 < 0) bx0 = 0;
                    if (bx1 >= nbx) bx1 = nbx - 1;

                    for (int32_t by = by0; by <= by1; ++by) {
                        float bloY = static_cast<float>(by) * bin_h;
                        float bhiY = static_cast<float>(by + 1) * bin_h;
                        float topY = (y1v < bhiY) ? y1v : bhiY;
                        float botY = (y0v > bloY) ? y0v : bloY;
                        float oy = topY - botY;
                        if (oy <= 0.0f) continue;
                        int32_t rowOff = (by - rTileStart) * nbx;
                        for (int32_t bx = bx0; bx <= bx1; ++bx) {
                            float bloX = static_cast<float>(bx) * bin_w;
                            float bhiX = static_cast<float>(bx + 1) * bin_w;
                            float topX = (x1v < bhiX) ? x1v : bhiX;
                            float botX = (x0v > bloX) ? x0v : bloX;
                            float ox = topX - botX;
                            if (ox > 0.0f) {
                                int32_t idx = rowOff + bx;
                                dm.SetValue(idx, dm.GetValue(idx) + ox * oy);
                            }
                        }
                    }
                }
                PipeBarrier<PIPE_ALL>();
            }

            DataCopyExtParams cpDm{1, static_cast<uint32_t>(dmCount * sizeof(float)), 0, 0, 0};
            DataCopyPad(dmGm[static_cast<uint64_t>(rTileStart) * nbx], dm, cpDm);
            PipeBarrier<PIPE_ALL>();
        }
    }

private:
    TPipe pipe;
    GlobalTensor<float> cxGm, cyGm, cwGm, chGm, dmGm;
    TBuf<TPosition::VECCALC> cxBuf, cyBuf, cwBuf, chBuf, x1Buf, y1Buf, dmBuf;
    int32_t N_cells, nbx, nby;
    float bin_w, bin_h, inv_bw, inv_bh;
};

extern "C" __global__ __aicore__ void dreamplace_wa_wirelength_kernel(
    GM_ADDR pin_x, GM_ADDR pin_y, GM_ADDR net_ptr, GM_ADDR net_weight,
    GM_ADDR grad_x, GM_ADDR grad_y, int32_t N_nets, int32_t P, float inv_gamma) {
    DreamplaceWaOp op;
    op.Init(pin_x, pin_y, net_ptr, net_weight, grad_x, grad_y, N_nets, P, inv_gamma);
    op.Process();
}

extern "C" __global__ __aicore__ void dreamplace_density_map_kernel(
    GM_ADDR cell_x, GM_ADDR cell_y, GM_ADDR cell_w, GM_ADDR cell_h,
    GM_ADDR density_map, int32_t N_cells, float bin_w, float bin_h,
    int32_t num_bins_x, int32_t num_bins_y) {
    DreamplaceDensityOp op;
    op.Init(cell_x, cell_y, cell_w, cell_h, density_map, N_cells, bin_w, bin_h, num_bins_x, num_bins_y);
    op.Process();
}

void launch_dreamplace_wa_wirelength(
    uint32_t blockDim, void* stream,
    void* pin_x, void* pin_y, void* net_ptr, void* net_weight,
    void* grad_x, void* grad_y, int32_t N_nets, int32_t P, float inv_gamma) {
    dreamplace_wa_wirelength_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(pin_x), reinterpret_cast<uint8_t*>(pin_y),
        reinterpret_cast<uint8_t*>(net_ptr), reinterpret_cast<uint8_t*>(net_weight),
        reinterpret_cast<uint8_t*>(grad_x), reinterpret_cast<uint8_t*>(grad_y),
        N_nets, P, inv_gamma);
}

void launch_dreamplace_density_map(
    uint32_t blockDim, void* stream,
    void* cell_x, void* cell_y, void* cell_w, void* cell_h,
    void* density_map, int32_t N_cells, float bin_w, float bin_h,
    int32_t num_bins_x, int32_t num_bins_y) {
    dreamplace_density_map_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(cell_x), reinterpret_cast<uint8_t*>(cell_y),
        reinterpret_cast<uint8_t*>(cell_w), reinterpret_cast<uint8_t*>(cell_h),
        reinterpret_cast<uint8_t*>(density_map), N_cells, bin_w, bin_h, num_bins_x, num_bins_y);
}

EOF

cat <<'EOF' > /workspace/csrc/binding.cpp
#include <pybind11/pybind11.h>
#include <torch/extension.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include <algorithm>
#include <cstdint>
#include <tuple>

namespace py = pybind11;

void launch_dreamplace_wa_wirelength(
    uint32_t blockDim, void* stream,
    void* pin_x, void* pin_y, void* net_ptr, void* net_weight,
    void* grad_x, void* grad_y,
    int32_t N_nets, int32_t P, float inv_gamma);

void launch_dreamplace_density_map(
    uint32_t blockDim, void* stream,
    void* cell_x, void* cell_y, void* cell_w, void* cell_h,
    void* density_map,
    int32_t N_cells, float bin_w, float bin_h, int32_t num_bins_x, int32_t num_bins_y);

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> dreamplace_electric_field_op(
    torch::Tensor pin_x, torch::Tensor pin_y,
    torch::Tensor net_ptr, torch::Tensor net_weight, double gamma,
    torch::Tensor cell_x, torch::Tensor cell_y,
    torch::Tensor cell_w, torch::Tensor cell_h,
    double bin_w, double bin_h, int64_t num_bins_x, int64_t num_bins_y) {
    int32_t P = static_cast<int32_t>(pin_x.numel());
    int32_t N_nets = static_cast<int32_t>(net_weight.numel());
    int32_t N_cells = static_cast<int32_t>(cell_x.numel());
    int32_t nbx = static_cast<int32_t>(num_bins_x);
    int32_t nby = static_cast<int32_t>(num_bins_y);
    TORCH_CHECK(gamma > 0.0, "gamma must be > 0");
    TORCH_CHECK(bin_w > 0.0 && bin_h > 0.0, "bin_w and bin_h must be > 0");
    TORCH_CHECK(nbx >= 0 && nby >= 0 && nbx <= 2048 && nby <= 2048,
        "grid size (num_bins_x, num_bins_y) must be within [0, 2048], got (", nbx, ", ", nby, ")");
    auto opts = pin_x.options().dtype(torch::kFloat32);
    auto grad_x = torch::empty({P}, opts);
    auto grad_y = torch::empty({P}, opts);
    auto density_map = torch::empty({nby, nbx}, opts);

    auto px_c = pin_x.contiguous();
    auto py_c = pin_y.contiguous();
    auto np_c = net_ptr.to(torch::kInt32).contiguous();
    auto nw_c = net_weight.contiguous();
    auto cx_c = cell_x.contiguous();
    auto cy_c = cell_y.contiguous();
    auto cw_c = cell_w.contiguous();
    auto ch_c = cell_h.contiguous();
    auto stream = c10_npu::getCurrentNPUStream().stream();

    if (N_nets > 0) {
        TORCH_CHECK(np_c.numel() == N_nets + 1, "net_ptr must have N_nets + 1 elements");
        auto degs = np_c.narrow(0, 1, N_nets) - np_c.narrow(0, 0, N_nets);
        int64_t max_deg = degs.max().item<int64_t>();
        int64_t min_deg = degs.min().item<int64_t>();
        TORCH_CHECK(min_deg >= 0 && max_deg <= 1024,
            "net degree must be in [0, 1024], got min=", min_deg, " max=", max_deg);
    }
    if (N_nets > 0 && P > 0) {
        uint32_t bdWa = static_cast<uint32_t>(std::min<int32_t>(N_nets, 40));
        launch_dreamplace_wa_wirelength(
            bdWa, stream,
            px_c.data_ptr(), py_c.data_ptr(), np_c.data_ptr(), nw_c.data_ptr(),
            grad_x.data_ptr(), grad_y.data_ptr(),
            N_nets, P, static_cast<float>(1.0 / gamma));
    }
    if (nbx > 0 && nby > 0) {
        uint32_t bdDm = static_cast<uint32_t>(std::min<int32_t>(nby, 40));
        launch_dreamplace_density_map(
            bdDm, stream,
            cx_c.data_ptr(), cy_c.data_ptr(), cw_c.data_ptr(), ch_c.data_ptr(),
            density_map.data_ptr(),
            N_cells, static_cast<float>(bin_w), static_cast<float>(bin_h), nbx, nby);
    }
    return {grad_x, grad_y, density_map};
}

PYBIND11_MODULE(c2a_ext, m) {
    m.def("dreamplace_electric_field", &dreamplace_electric_field_op, "DREAMPlace WA Wirelength Gradient + Density Map Ascend C");
}

EOF

cat <<'EOF' > /workspace/solution.py
import torch
import c2a_ext

def dreamplace_electric_field(
    pin_x: torch.Tensor,
    pin_y: torch.Tensor,
    net_ptr: torch.Tensor,
    net_weight: torch.Tensor,
    gamma: float,
    cell_x: torch.Tensor,
    cell_y: torch.Tensor,
    cell_w: torch.Tensor,
    cell_h: torch.Tensor,
    bin_w: float,
    bin_h: float,
    num_bins_x: int,
    num_bins_y: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return c2a_ext.dreamplace_electric_field(
        pin_x, pin_y, net_ptr, net_weight, float(gamma),
        cell_x, cell_y, cell_w, cell_h, float(bin_w), float(bin_h),
        int(num_bins_x), int(num_bins_y),
    )
EOF

cd /workspace
bash build.sh
