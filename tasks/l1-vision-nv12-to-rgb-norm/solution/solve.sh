#!/usr/bin/env bash
set -euo pipefail
cd /workspace

cat << 'KERNEL_EOF' > csrc/kernel.cpp
#include "kernel_operator.h"
#include <cstdint>

using namespace AscendC;

constexpr int32_t TILE_W = 1024;

class Nv12ToRgbNormOracle {
public:
    __aicore__ inline Nv12ToRgbNormOracle() {}

    __aicore__ inline void Init(
        GM_ADDR y_plane, GM_ADDR uv_plane, GM_ADDR mean, GM_ADDR inv_std, GM_ADDR out,
        int64_t B, int64_t H, int64_t W) {
        int64_t planeSize = H * W;
        yGm.SetGlobalBuffer((__gm__ uint8_t*)y_plane, B * planeSize);
        uvGm.SetGlobalBuffer((__gm__ uint8_t*)uv_plane, B * (H / 2) * W);
        meanGm.SetGlobalBuffer((__gm__ float*)mean, 3);
        invStdGm.SetGlobalBuffer((__gm__ float*)inv_std, 3);
        outGm.SetGlobalBuffer((__gm__ half*)out, B * 3 * planeSize);
        this->B = B;
        this->H = H;
        this->W = W;

        pipe.InitBuffer(u8Buf, TILE_W * sizeof(uint8_t));
        pipe.InitBuffer(hTmpBuf, TILE_W * sizeof(half));
        pipe.InitBuffer(hOutBuf, TILE_W * sizeof(half));
        pipe.InitBuffer(yFBuf, TILE_W * sizeof(float));
        pipe.InitBuffer(uvFBuf, TILE_W * sizeof(float));
        pipe.InitBuffer(uFBuf, TILE_W * sizeof(float));
        pipe.InitBuffer(vFBuf, TILE_W * sizeof(float));
        pipe.InitBuffer(rvFBuf, TILE_W * sizeof(float));
        pipe.InitBuffer(guvFBuf, TILE_W * sizeof(float));
        pipe.InitBuffer(buFBuf, TILE_W * sizeof(float));
        pipe.InitBuffer(tmpFBuf, TILE_W * sizeof(float));
        pipe.InitBuffer(uIdxBuf, TILE_W * sizeof(uint32_t));
        pipe.InitBuffer(vIdxBuf, TILE_W * sizeof(uint32_t));
        pipe.InitBuffer(paramBuf, 16 * sizeof(float));
    }

    __aicore__ inline void LoadU8(LocalTensor<uint8_t>& dst, const GlobalTensor<uint8_t>& src, int64_t gmOff, int32_t len) {
        if ((gmOff & 31) == 0 && (len & 31) == 0) {
            DataCopy(dst, src[gmOff], len);
        } else {
            DataCopyExtParams copyParams{1, static_cast<uint32_t>(len), 0, 0, 0};
            DataCopyPadExtParams<uint8_t> padParams{false, 0, 0, 0};
            DataCopyPad(dst, src[gmOff], copyParams, padParams);
        }
    }

    __aicore__ inline void StoreF16(const GlobalTensor<half>& dst, LocalTensor<half>& src, int64_t gmOff, int32_t len) {
        if ((gmOff & 15) == 0 && (len & 15) == 0) {
            DataCopy(dst[gmOff], src, len);
        } else {
            DataCopyExtParams copyParams{1, static_cast<uint32_t>(len * sizeof(half)), 0, 0, 0};
            DataCopyPad(dst[gmOff], src, copyParams);
        }
    }

    __aicore__ inline void Process() {
        int64_t coreIdx = GetBlockIdx();
        int64_t coreNum = GetBlockNum();
        int64_t halfH = H / 2;
        int64_t totalRowPairs = B * halfH;
        int64_t planeSize = H * W;

        LocalTensor<uint8_t> u8Loc = u8Buf.Get<uint8_t>();
        LocalTensor<half> hTmp = hTmpBuf.Get<half>();
        LocalTensor<half> hOut = hOutBuf.Get<half>();
        LocalTensor<float> yF = yFBuf.Get<float>();
        LocalTensor<float> uvF = uvFBuf.Get<float>();
        LocalTensor<float> uF = uFBuf.Get<float>();
        LocalTensor<float> vF = vFBuf.Get<float>();
        LocalTensor<float> rvF = rvFBuf.Get<float>();
        LocalTensor<float> guvF = guvFBuf.Get<float>();
        LocalTensor<float> buF = buFBuf.Get<float>();
        LocalTensor<float> tmpF = tmpFBuf.Get<float>();
        LocalTensor<uint32_t> uIdx = uIdxBuf.Get<uint32_t>();
        LocalTensor<uint32_t> vIdx = vIdxBuf.Get<uint32_t>();
        LocalTensor<float> pLoc = paramBuf.Get<float>();

        DataCopyExtParams pCopy{1, 12, 0, 0, 0};
        DataCopyPadExtParams<float> pPad{false, 0, 0, 0};
        DataCopyPad(pLoc, meanGm, pCopy, pPad);
        DataCopyPad(pLoc[8], invStdGm, pCopy, pPad);
        PipeBarrier<PIPE_ALL>();
        float negM0 = -pLoc.GetValue(0);
        float negM1 = -pLoc.GetValue(1);
        float negM2 = -pLoc.GetValue(2);
        float is0 = pLoc.GetValue(8);
        float is1 = pLoc.GetValue(9);
        float is2 = pLoc.GetValue(10);

        for (int32_t i = 0; i < TILE_W; ++i) {
            uint32_t pair = static_cast<uint32_t>(i & ~1);
            uIdx.SetValue(i, pair * static_cast<uint32_t>(sizeof(float)));
            vIdx.SetValue(i, (pair + 1u) * static_cast<uint32_t>(sizeof(float)));
        }
        PipeBarrier<PIPE_ALL>();

        constexpr float INV255 = 1.0f / 255.0f;

        for (int64_t rp = coreIdx; rp < totalRowPairs; rp += coreNum) {
            int64_t b = rp / halfH;
            int64_t h2 = rp % halfH;
            int64_t h0 = h2 * 2;
            int64_t uvRowOff = rp * W;
            int64_t outBBase = b * 3 * planeSize;

            for (int64_t off = 0; off < W; off += TILE_W) {
                int32_t len = static_cast<int32_t>((W - off < TILE_W) ? (W - off) : TILE_W);
                int32_t alignLen = ((len + 63) / 64) * 64;

                LoadU8(u8Loc, uvGm, uvRowOff + off, len);
                PipeBarrier<PIPE_ALL>();

                Cast(hTmp, u8Loc, RoundMode::CAST_NONE, alignLen);
                PipeBarrier<PIPE_V>();
                Cast(uvF, hTmp, RoundMode::CAST_NONE, alignLen);
                PipeBarrier<PIPE_V>();

                Muls(uvF, uvF, INV255, alignLen);
                PipeBarrier<PIPE_V>();
                Adds(uvF, uvF, -0.5f, alignLen);
                PipeBarrier<PIPE_V>();

                Gather(uF, uvF, uIdx, 0, alignLen);
                Gather(vF, uvF, vIdx, 0, alignLen);
                PipeBarrier<PIPE_V>();

                Muls(rvF, vF, 1.5748f, alignLen);
                Muls(buF, uF, 1.8556f, alignLen);
                Muls(guvF, uF, -0.1873f, alignLen);
                PipeBarrier<PIPE_V>();
                Axpy(guvF, vF, -0.4681f, alignLen);
                PipeBarrier<PIPE_V>();

                for (int64_t dh = 0; dh < 2; ++dh) {
                    int64_t rowOff = (h0 + dh) * W + off;
                    int64_t yOff = b * planeSize + rowOff;

                    LoadU8(u8Loc, yGm, yOff, len);
                    PipeBarrier<PIPE_ALL>();

                    Cast(hTmp, u8Loc, RoundMode::CAST_NONE, alignLen);
                    PipeBarrier<PIPE_V>();
                    Cast(yF, hTmp, RoundMode::CAST_NONE, alignLen);
                    PipeBarrier<PIPE_V>();
                    Muls(yF, yF, INV255, alignLen);
                    PipeBarrier<PIPE_V>();

                    // R channel
                    Add(tmpF, yF, rvF, alignLen);
                    PipeBarrier<PIPE_V>();
                    Maxs(tmpF, tmpF, 0.0f, alignLen);
                    PipeBarrier<PIPE_V>();
                    Mins(tmpF, tmpF, 1.0f, alignLen);
                    PipeBarrier<PIPE_V>();
                    Adds(tmpF, tmpF, negM0, alignLen);
                    PipeBarrier<PIPE_V>();
                    Muls(tmpF, tmpF, is0, alignLen);
                    PipeBarrier<PIPE_V>();
                    Cast(hOut, tmpF, RoundMode::CAST_RINT, alignLen);
                    PipeBarrier<PIPE_ALL>();
                    StoreF16(outGm, hOut, outBBase + 0 * planeSize + rowOff, len);
                    PipeBarrier<PIPE_ALL>();

                    // G channel
                    Add(tmpF, yF, guvF, alignLen);
                    PipeBarrier<PIPE_V>();
                    Maxs(tmpF, tmpF, 0.0f, alignLen);
                    PipeBarrier<PIPE_V>();
                    Mins(tmpF, tmpF, 1.0f, alignLen);
                    PipeBarrier<PIPE_V>();
                    Adds(tmpF, tmpF, negM1, alignLen);
                    PipeBarrier<PIPE_V>();
                    Muls(tmpF, tmpF, is1, alignLen);
                    PipeBarrier<PIPE_V>();
                    Cast(hOut, tmpF, RoundMode::CAST_RINT, alignLen);
                    PipeBarrier<PIPE_ALL>();
                    StoreF16(outGm, hOut, outBBase + 1 * planeSize + rowOff, len);
                    PipeBarrier<PIPE_ALL>();

                    // B channel
                    Add(tmpF, yF, buF, alignLen);
                    PipeBarrier<PIPE_V>();
                    Maxs(tmpF, tmpF, 0.0f, alignLen);
                    PipeBarrier<PIPE_V>();
                    Mins(tmpF, tmpF, 1.0f, alignLen);
                    PipeBarrier<PIPE_V>();
                    Adds(tmpF, tmpF, negM2, alignLen);
                    PipeBarrier<PIPE_V>();
                    Muls(tmpF, tmpF, is2, alignLen);
                    PipeBarrier<PIPE_V>();
                    Cast(hOut, tmpF, RoundMode::CAST_RINT, alignLen);
                    PipeBarrier<PIPE_ALL>();
                    StoreF16(outGm, hOut, outBBase + 2 * planeSize + rowOff, len);
                    PipeBarrier<PIPE_ALL>();
                }
            }
        }
    }

private:
    TPipe pipe;
    TBuf<TPosition::VECCALC> u8Buf, hTmpBuf, hOutBuf;
    TBuf<TPosition::VECCALC> yFBuf, uvFBuf, uFBuf, vFBuf, rvFBuf, guvFBuf, buFBuf, tmpFBuf;
    TBuf<TPosition::VECCALC> uIdxBuf, vIdxBuf, paramBuf;
    GlobalTensor<uint8_t> yGm, uvGm;
    GlobalTensor<float> meanGm, invStdGm;
    GlobalTensor<half> outGm;
    int64_t B, H, W;
};

extern "C" __global__ __aicore__ void nv12_to_rgb_norm_kernel(
    GM_ADDR y_plane, GM_ADDR uv_plane, GM_ADDR mean, GM_ADDR inv_std, GM_ADDR out,
    int64_t B, int64_t H, int64_t W) {
    Nv12ToRgbNormOracle op;
    op.Init(y_plane, uv_plane, mean, inv_std, out, B, H, W);
    op.Process();
}

void launch_nv12_to_rgb_norm(
    uint32_t blockDim, void* stream,
    void* y_plane, void* uv_plane, void* mean, void* inv_std, void* out,
    int64_t B, int64_t H, int64_t W) {
    nv12_to_rgb_norm_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(y_plane), reinterpret_cast<uint8_t*>(uv_plane),
        reinterpret_cast<uint8_t*>(mean), reinterpret_cast<uint8_t*>(inv_std),
        reinterpret_cast<uint8_t*>(out), B, H, W);
}
KERNEL_EOF

cat << 'SOL_EOF' > solution.py
import torch
import torch_npu
import c2a_ext

def nv12_to_rgb_norm(
    y_plane: torch.Tensor,
    uv_plane: torch.Tensor,
    mean: torch.Tensor,
    inv_std: torch.Tensor,
) -> torch.Tensor:
    return c2a_ext.nv12_to_rgb_norm(
        y_plane.contiguous(),
        uv_plane.contiguous(),
        mean.contiguous(),
        inv_std.contiguous(),
    )
SOL_EOF

bash build.sh
python3 dev_bench.py
