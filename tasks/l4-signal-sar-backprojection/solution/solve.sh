#!/usr/bin/env bash
set -euo pipefail
cat <<'EOF' > /workspace/csrc/kernel.cpp
#include "kernel_operator.h"
#include <cstdint>

using namespace AscendC;

constexpr int32_t TILE_PIX = 256;
constexpr int32_t MAX_RANGE = 2048;
constexpr int32_t PULSE_POS_CHUNK = 64;

class SarBackprojectionOp {
public:
    __aicore__ inline void Init(
        GM_ADDR pulses_re, GM_ADDR pulses_im, GM_ADDR plat_pos,
        GM_ADDR img_x, GM_ADDR img_y, GM_ADDR img_re, GM_ADDR img_im,
        int32_t N_pixels_, int32_t N_pulses_, int32_t N_range_,
        float r0_, float inv_dr_, float k_phase_) {
        N_pixels = N_pixels_; N_pulses = N_pulses_; N_range = N_range_;
        r0 = r0_; inv_dr = inv_dr_; k_phase = k_phase_;
        pReGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(pulses_re), static_cast<uint64_t>(N_pulses) * N_range);
        pImGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(pulses_im), static_cast<uint64_t>(N_pulses) * N_range);
        posGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(plat_pos), static_cast<uint64_t>(N_pulses) * 3);
        ixGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(img_x), static_cast<uint64_t>(N_pixels));
        iyGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(img_y), static_cast<uint64_t>(N_pixels));
        orGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(img_re), static_cast<uint64_t>(N_pixels));
        oiGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(img_im), static_cast<uint64_t>(N_pixels));

        pipe.InitBuffer(pReBuf, MAX_RANGE * sizeof(float));
        pipe.InitBuffer(pImBuf, MAX_RANGE * sizeof(float));
        pipe.InitBuffer(posBuf, PULSE_POS_CHUNK * 3 * sizeof(float) + 32);

        pipe.InitBuffer(xBuf, TILE_PIX * sizeof(float));
        pipe.InitBuffer(yBuf, TILE_PIX * sizeof(float));
        pipe.InitBuffer(accReBuf, TILE_PIX * sizeof(float));
        pipe.InitBuffer(accImBuf, TILE_PIX * sizeof(float));
        pipe.InitBuffer(dxBuf, TILE_PIX * sizeof(float));
        pipe.InitBuffer(dyBuf, TILE_PIX * sizeof(float));
        pipe.InitBuffer(rBuf, TILE_PIX * sizeof(float));
        pipe.InitBuffer(uBuf, TILE_PIX * sizeof(float));
        pipe.InitBuffer(ucBuf, TILE_PIX * sizeof(float));
        pipe.InitBuffer(idxI32Buf, TILE_PIX * sizeof(int32_t));
        pipe.InitBuffer(fracBuf, TILE_PIX * sizeof(float));
        pipe.InitBuffer(re0Buf, TILE_PIX * sizeof(float));
        pipe.InitBuffer(re1Buf, TILE_PIX * sizeof(float));
        pipe.InitBuffer(im0Buf, TILE_PIX * sizeof(float));
        pipe.InitBuffer(im1Buf, TILE_PIX * sizeof(float));
        pipe.InitBuffer(cBuf, TILE_PIX * sizeof(float));
        pipe.InitBuffer(sBuf, TILE_PIX * sizeof(float));
        pipe.InitBuffer(validBuf, TILE_PIX * sizeof(float));
        pipe.InitBuffer(onesBuf, TILE_PIX * sizeof(float));
        pipe.InitBuffer(zerosBuf, TILE_PIX * sizeof(float));
        pipe.InitBuffer(m0Buf, 64);
        pipe.InitBuffer(m1Buf, 64);
        pipe.InitBuffer(trigTmpBuf, 16384); // 16 KB shared tmp for Sin/Cos
    }

    __aicore__ inline void Process() {
        int32_t coreIdx = GetBlockIdx();
        int32_t coreNum = GetBlockNum();

        LocalTensor<float> pRe = pReBuf.Get<float>();
        LocalTensor<float> pIm = pImBuf.Get<float>();
        LocalTensor<float> posUb = posBuf.Get<float>();
        LocalTensor<float> xUb = xBuf.Get<float>();
        LocalTensor<float> yUb = yBuf.Get<float>();
        LocalTensor<float> accRe = accReBuf.Get<float>();
        LocalTensor<float> accIm = accImBuf.Get<float>();
        LocalTensor<float> dx = dxBuf.Get<float>();
        LocalTensor<float> dy = dyBuf.Get<float>();
        LocalTensor<float> R = rBuf.Get<float>();
        LocalTensor<float> u = uBuf.Get<float>();
        LocalTensor<float> uc = ucBuf.Get<float>();
        LocalTensor<int32_t> idxI32 = idxI32Buf.Get<int32_t>();
        LocalTensor<float> frac = fracBuf.Get<float>();
        LocalTensor<float> re0 = re0Buf.Get<float>();
        LocalTensor<float> re1 = re1Buf.Get<float>();
        LocalTensor<float> im0 = im0Buf.Get<float>();
        LocalTensor<float> im1 = im1Buf.Get<float>();
        LocalTensor<float> cUb = cBuf.Get<float>();
        LocalTensor<float> sUb = sBuf.Get<float>();
        LocalTensor<float> validF = validBuf.Get<float>();
        LocalTensor<float> ones = onesBuf.Get<float>();
        LocalTensor<float> zeros = zerosBuf.Get<float>();
        LocalTensor<uint8_t> m0 = m0Buf.Get<uint8_t>();
        LocalTensor<uint8_t> m1 = m1Buf.Get<uint8_t>();
        LocalTensor<uint8_t> trigTmp = trigTmpBuf.Get<uint8_t>();

        Duplicate(ones, 1.0f, TILE_PIX);
        Duplicate(zeros, 0.0f, TILE_PIX);
        PipeBarrier<PIPE_V>();

        float maxU = static_cast<float>(N_range - 1);
        float maxBinF = static_cast<float>(N_range - 2);
        DataCopyExtParams cpRange{1, static_cast<uint32_t>(N_range * sizeof(float)), 0, 0, 0};
        DataCopyPadExtParams<float> padZ{false, 0, 0, 0.0f};

        for (int32_t pBase = coreIdx * TILE_PIX; pBase < N_pixels; pBase += coreNum * TILE_PIX) {
            int32_t curPix = N_pixels - pBase;
            if (curPix > TILE_PIX) curPix = TILE_PIX;
            DataCopyExtParams cpPix{1, static_cast<uint32_t>(curPix * sizeof(float)), 0, 0, 0};
            DataCopyPad(xUb, ixGm[pBase], cpPix, padZ);
            DataCopyPad(yUb, iyGm[pBase], cpPix, padZ);
            Duplicate(accRe, 0.0f, TILE_PIX);
            Duplicate(accIm, 0.0f, TILE_PIX);
            PipeBarrier<PIPE_ALL>();

            for (int32_t pChunk = 0; pChunk < N_pulses; pChunk += PULSE_POS_CHUNK) {
                int32_t cPulses = N_pulses - pChunk;
                if (cPulses > PULSE_POS_CHUNK) cPulses = PULSE_POS_CHUNK;
                DataCopyExtParams cpPos{1, static_cast<uint32_t>(cPulses * 3 * sizeof(float)), 0, 0, 0};
                DataCopyPad(posUb, posGm[static_cast<uint64_t>(pChunk) * 3], cpPos, padZ);
                PipeBarrier<PIPE_ALL>();

                for (int32_t lp = 0; lp < cPulses; ++lp) {
                    int32_t p = pChunk + lp;
                    float px = posUb.GetValue(lp * 3 + 0);
                    float py = posUb.GetValue(lp * 3 + 1);
                    float pz = posUb.GetValue(lp * 3 + 2);
                    float pz2 = pz * pz;

                    DataCopyPad(pRe, pReGm[static_cast<uint64_t>(p) * N_range], cpRange, padZ);
                    DataCopyPad(pIm, pImGm[static_cast<uint64_t>(p) * N_range], cpRange, padZ);
                    PipeBarrier<PIPE_ALL>();

                    Adds(dx, xUb, -px, TILE_PIX);
                    Adds(dy, yUb, -py, TILE_PIX);
                    PipeBarrier<PIPE_V>();
                    Mul(dx, dx, dx, TILE_PIX);
                    Mul(dy, dy, dy, TILE_PIX);
                    PipeBarrier<PIPE_V>();
                    Add(R, dx, dy, TILE_PIX);
                    PipeBarrier<PIPE_V>();
                    Adds(R, R, pz2, TILE_PIX);
                    PipeBarrier<PIPE_V>();
                    Sqrt(R, R, TILE_PIX);
                    PipeBarrier<PIPE_V>();

                    Adds(u, R, -r0, TILE_PIX);
                    PipeBarrier<PIPE_V>();
                    Muls(u, u, inv_dr, TILE_PIX);
                    PipeBarrier<PIPE_V>();

                    CompareScalar(m0, u, 0.0f, CMPMODE::GE, TILE_PIX);
                    CompareScalar(m1, u, maxU, CMPMODE::LT, TILE_PIX);
                    PipeBarrier<PIPE_V>();
                    Select(validF, m0, ones, zeros, SELMODE::VSEL_TENSOR_TENSOR_MODE, TILE_PIX);
                    PipeBarrier<PIPE_V>();
                    Select(validF, m1, validF, zeros, SELMODE::VSEL_TENSOR_TENSOR_MODE, TILE_PIX);

                    Maxs(uc, u, 0.0f, TILE_PIX);
                    PipeBarrier<PIPE_V>();
                    Mins(uc, uc, maxBinF, TILE_PIX);
                    PipeBarrier<PIPE_V>();
                    Cast(idxI32, uc, RoundMode::CAST_FLOOR, TILE_PIX);
                    PipeBarrier<PIPE_V>();
                    Cast(frac, idxI32, RoundMode::CAST_NONE, TILE_PIX);
                    PipeBarrier<PIPE_V>();
                    Sub(frac, u, frac, TILE_PIX);
                    Muls(idxI32, idxI32, 4, TILE_PIX);
                    PipeBarrier<PIPE_V>();

                    LocalTensor<uint32_t> offU32 = idxI32.ReinterpretCast<uint32_t>();
                    Gather(re0, pRe, offU32, 0, TILE_PIX);
                    Gather(re1, pRe, offU32, 4, TILE_PIX);
                    Gather(im0, pIm, offU32, 0, TILE_PIX);
                    Gather(im1, pIm, offU32, 4, TILE_PIX);
                    PipeBarrier<PIPE_V>();

                    Sub(re1, re1, re0, TILE_PIX);
                    Sub(im1, im1, im0, TILE_PIX);
                    PipeBarrier<PIPE_V>();
                    Mul(re1, re1, frac, TILE_PIX);
                    Mul(im1, im1, frac, TILE_PIX);
                    PipeBarrier<PIPE_V>();
                    Add(re0, re0, re1, TILE_PIX);
                    Add(im0, im0, im1, TILE_PIX);
                    PipeBarrier<PIPE_V>();
                    Mul(re0, re0, validF, TILE_PIX);
                    Mul(im0, im0, validF, TILE_PIX);

                    Muls(uc, R, k_phase, TILE_PIX);
                    PipeBarrier<PIPE_V>();
                    Cos(cUb, uc, trigTmp, TILE_PIX);
                    PipeBarrier<PIPE_V>();
                    Sin(sUb, uc, trigTmp, TILE_PIX);
                    PipeBarrier<PIPE_V>();

                    Mul(dx, re0, cUb, TILE_PIX);
                    Mul(dy, im0, sUb, TILE_PIX);
                    PipeBarrier<PIPE_V>();
                    Sub(dx, dx, dy, TILE_PIX);
                    PipeBarrier<PIPE_V>();
                    Add(accRe, accRe, dx, TILE_PIX);

                    Mul(dx, re0, sUb, TILE_PIX);
                    Mul(dy, im0, cUb, TILE_PIX);
                    PipeBarrier<PIPE_V>();
                    Add(dx, dx, dy, TILE_PIX);
                    PipeBarrier<PIPE_V>();
                    Add(accIm, accIm, dx, TILE_PIX);
                    PipeBarrier<PIPE_V>();
                }
            }

            PipeBarrier<PIPE_ALL>();
            DataCopyPad(orGm[pBase], accRe, cpPix);
            DataCopyPad(oiGm[pBase], accIm, cpPix);
            PipeBarrier<PIPE_ALL>();
        }
    }

private:
    TPipe pipe;
    GlobalTensor<float> pReGm, pImGm, posGm, ixGm, iyGm, orGm, oiGm;
    TBuf<TPosition::VECCALC> pReBuf, pImBuf, posBuf;
    TBuf<TPosition::VECCALC> xBuf, yBuf, accReBuf, accImBuf, dxBuf, dyBuf, rBuf, uBuf, ucBuf;
    TBuf<TPosition::VECCALC> idxI32Buf, fracBuf, re0Buf, re1Buf, im0Buf, im1Buf;
    TBuf<TPosition::VECCALC> cBuf, sBuf, validBuf, onesBuf, zerosBuf, m0Buf, m1Buf, trigTmpBuf;
    int32_t N_pixels, N_pulses, N_range;
    float r0, inv_dr, k_phase;
};

extern "C" __global__ __aicore__ void sar_backprojection_kernel(
    GM_ADDR pulses_re, GM_ADDR pulses_im, GM_ADDR plat_pos,
    GM_ADDR img_x, GM_ADDR img_y, GM_ADDR img_re, GM_ADDR img_im,
    int32_t N_pixels, int32_t N_pulses, int32_t N_range,
    float r0, float inv_dr, float k_phase) {
    SarBackprojectionOp op;
    op.Init(pulses_re, pulses_im, plat_pos, img_x, img_y, img_re, img_im,
            N_pixels, N_pulses, N_range, r0, inv_dr, k_phase);
    op.Process();
}

void launch_sar_backprojection(
    uint32_t blockDim, void* stream,
    void* pulses_re, void* pulses_im, void* plat_pos,
    void* img_x, void* img_y, void* img_re, void* img_im,
    int32_t N_pixels, int32_t N_pulses, int32_t N_range,
    float r0, float inv_dr, float k_phase) {
    sar_backprojection_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(pulses_re), reinterpret_cast<uint8_t*>(pulses_im),
        reinterpret_cast<uint8_t*>(plat_pos), reinterpret_cast<uint8_t*>(img_x),
        reinterpret_cast<uint8_t*>(img_y), reinterpret_cast<uint8_t*>(img_re),
        reinterpret_cast<uint8_t*>(img_im), N_pixels, N_pulses, N_range, r0, inv_dr, k_phase);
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

void launch_sar_backprojection(
    uint32_t blockDim, void* stream,
    void* pulses_re, void* pulses_im, void* plat_pos,
    void* img_x, void* img_y, void* img_re, void* img_im,
    int32_t N_pixels, int32_t N_pulses, int32_t N_range,
    float r0, float inv_dr, float k_phase);

std::tuple<torch::Tensor, torch::Tensor> sar_backprojection_op(
    torch::Tensor pulses_re, torch::Tensor pulses_im,
    torch::Tensor plat_pos, torch::Tensor img_x, torch::Tensor img_y,
    double r0, double dr, double k_phase) {
    int32_t H = static_cast<int32_t>(img_x.size(0));
    int32_t W = static_cast<int32_t>(img_x.size(1));
    int32_t N_pixels = H * W;
    int32_t N_pulses = static_cast<int32_t>(pulses_re.size(0));
    int32_t N_range = static_cast<int32_t>(pulses_re.size(1));
    auto opts = img_x.options().dtype(torch::kFloat32);
    auto img_re = torch::empty({H, W}, opts);
    auto img_im = torch::empty({H, W}, opts);
    if (N_pixels == 0 || N_pulses == 0 || N_range < 2) return {img_re, img_im};
    auto pr_c = pulses_re.contiguous();
    auto pi_c = pulses_im.contiguous();
    auto pp_c = plat_pos.contiguous();
    auto ix_c = img_x.contiguous();
    auto iy_c = img_y.contiguous();
    auto stream = c10_npu::getCurrentNPUStream().stream();
    int32_t tiles = (N_pixels + 255) / 256;
    uint32_t blockDim = static_cast<uint32_t>(std::min<int32_t>(tiles, 40));
    if (blockDim < 1u) blockDim = 1u;
    launch_sar_backprojection(
        blockDim, stream,
        pr_c.data_ptr(), pi_c.data_ptr(), pp_c.data_ptr(),
        ix_c.data_ptr(), iy_c.data_ptr(), img_re.data_ptr(), img_im.data_ptr(),
        N_pixels, N_pulses, N_range,
        static_cast<float>(r0), static_cast<float>(1.0 / dr), static_cast<float>(k_phase));
    return {img_re, img_im};
}

PYBIND11_MODULE(c2a_ext, m) {
    m.def("sar_backprojection", &sar_backprojection_op, "SAR 2D Time-Domain Backprojection Ascend C");
}

EOF

cat <<'EOF' > /workspace/solution.py
import torch
import c2a_ext

def sar_backprojection(
    pulses_re: torch.Tensor,
    pulses_im: torch.Tensor,
    plat_pos: torch.Tensor,
    img_x: torch.Tensor,
    img_y: torch.Tensor,
    r0: float,
    dr: float,
    k_phase: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    return c2a_ext.sar_backprojection(
        pulses_re, pulses_im, plat_pos, img_x, img_y,
        float(r0), float(dr), float(k_phase),
    )
EOF

cd /workspace
bash build.sh
