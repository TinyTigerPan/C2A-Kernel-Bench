#!/usr/bin/env bash
set -euo pipefail
cd /workspace

cat << 'KERNEL_EOF' > csrc/kernel.cpp
#include "kernel_operator.h"
#include <cstdint>

using namespace AscendC;

// Clean Ascend C Oracle baseline: per-row tiled D (TILE_D=512), stores res_f32
// in UB (MAX_D=8192) to avoid GM re-read. Leaves headroom for persistent per-batch
// gate/scale/shift caching, multi-row vectorization, and MTE2/V/MTE3 double buffering.
constexpr int32_t TILE_D = 512;
constexpr int32_t MAX_D = 8192;

class DitAdalnModulateOracle {
public:
    __aicore__ inline DitAdalnModulateOracle() {}
    __aicore__ inline void Init(
        GM_ADDR x, GM_ADDR residual, GM_ADDR gate_msa, GM_ADDR scale, GM_ADDR shift,
        GM_ADDR mod_out, GM_ADDR res_out,
        int64_t B, int64_t S, int64_t D, float eps) {
        int64_t total = B * S * D;
        xGm.SetGlobalBuffer((__gm__ bfloat16_t*)x, total);
        resGm.SetGlobalBuffer((__gm__ bfloat16_t*)residual, total);
        gateGm.SetGlobalBuffer((__gm__ bfloat16_t*)gate_msa, B * D);
        scaleGm.SetGlobalBuffer((__gm__ bfloat16_t*)scale, B * D);
        shiftGm.SetGlobalBuffer((__gm__ bfloat16_t*)shift, B * D);
        modOutGm.SetGlobalBuffer((__gm__ bfloat16_t*)mod_out, total);
        resOutGm.SetGlobalBuffer((__gm__ bfloat16_t*)res_out, total);
        this->B = B; this->S = S; this->D = D; this->eps = eps;

        pipe.InitBuffer(bf0Buf, TILE_D * sizeof(bfloat16_t));
        pipe.InitBuffer(bf1Buf, TILE_D * sizeof(bfloat16_t));
        pipe.InitBuffer(bf2Buf, TILE_D * sizeof(bfloat16_t));
        pipe.InitBuffer(bfOutBuf, TILE_D * sizeof(bfloat16_t));
        pipe.InitBuffer(f0Buf, TILE_D * sizeof(float));
        pipe.InitBuffer(f1Buf, TILE_D * sizeof(float));
        pipe.InitBuffer(f2Buf, TILE_D * sizeof(float));
        pipe.InitBuffer(workBuf, TILE_D * sizeof(float));
        pipe.InitBuffer(resRowBuf, MAX_D * sizeof(float));
    }

    __aicore__ inline void Process() {
        int64_t coreIdx = GetBlockIdx();
        int64_t coreNum = GetBlockNum();
        int64_t totalRows = B * S;

        LocalTensor<bfloat16_t> bf0 = bf0Buf.Get<bfloat16_t>();
        LocalTensor<bfloat16_t> bf1 = bf1Buf.Get<bfloat16_t>();
        LocalTensor<bfloat16_t> bf2 = bf2Buf.Get<bfloat16_t>();
        LocalTensor<bfloat16_t> bfOut = bfOutBuf.Get<bfloat16_t>();
        LocalTensor<float> f0 = f0Buf.Get<float>();
        LocalTensor<float> f1 = f1Buf.Get<float>();
        LocalTensor<float> f2 = f2Buf.Get<float>();
        LocalTensor<float> work = workBuf.Get<float>();
        LocalTensor<float> resRow = resRowBuf.Get<float>();

        float invD = 1.0f / static_cast<float>(D);

        for (int64_t row = coreIdx; row < totalRows; row += coreNum) {
            int64_t b = row / S;
            int64_t rowBase = row * D;
            int64_t bBase = b * D;

            // Pass 1: res_f32 = residual + gate_msa * x, store res_out, accumulate sum
            float sumVal = 0.0f;
            for (int64_t off = 0; off < D; off += TILE_D) {
                int32_t len = static_cast<int32_t>((D - off < TILE_D) ? (D - off) : TILE_D);
                DataCopy(bf0, xGm[rowBase + off], len);
                DataCopy(bf1, resGm[rowBase + off], len);
                DataCopy(bf2, gateGm[bBase + off], len);
                PipeBarrier<PIPE_ALL>();

                Cast(f0, bf0, RoundMode::CAST_NONE, len);
                Cast(f1, bf1, RoundMode::CAST_NONE, len);
                Cast(f2, bf2, RoundMode::CAST_NONE, len);
                PipeBarrier<PIPE_V>();

                Mul(f0, f0, f2, len);
                PipeBarrier<PIPE_V>();
                Add(resRow[off], f1, f0, len);
                PipeBarrier<PIPE_V>();

                Cast(bfOut, resRow[off], RoundMode::CAST_RINT, len);
                PipeBarrier<PIPE_ALL>();
                DataCopy(resOutGm[rowBase + off], bfOut, len);

                ReduceSum<float>(f0, resRow[off], work, len);
                PipeBarrier<PIPE_ALL>();
                sumVal += f0.GetValue(0);
                PipeBarrier<PIPE_ALL>();
            }

            float mean = sumVal * invD;
            float negMean = -mean;

            // Pass 2: compute variance from UB-resident resRow
            float varSum = 0.0f;
            for (int64_t off = 0; off < D; off += TILE_D) {
                int32_t len = static_cast<int32_t>((D - off < TILE_D) ? (D - off) : TILE_D);
                Adds(f0, resRow[off], negMean, len);
                PipeBarrier<PIPE_V>();
                Mul(f1, f0, f0, len);
                PipeBarrier<PIPE_V>();
                ReduceSum<float>(f2, f1, work, len);
                PipeBarrier<PIPE_ALL>();
                varSum += f2.GetValue(0);
                PipeBarrier<PIPE_ALL>();
            }

            float varEps = varSum * invD + eps;
            Duplicate(f0, varEps, 8);
            PipeBarrier<PIPE_V>();
            Rsqrt(f1, f0, 8);
            PipeBarrier<PIPE_ALL>();
            float rstd = f1.GetValue(0);
            rstd = rstd * (1.5f - 0.5f * varEps * rstd * rstd);
            PipeBarrier<PIPE_ALL>();

            // Pass 3: normalize + modulate with (1 + scale) and shift
            for (int64_t off = 0; off < D; off += TILE_D) {
                int32_t len = static_cast<int32_t>((D - off < TILE_D) ? (D - off) : TILE_D);
                DataCopy(bf0, scaleGm[bBase + off], len);
                DataCopy(bf1, shiftGm[bBase + off], len);
                PipeBarrier<PIPE_ALL>();

                Cast(f0, bf0, RoundMode::CAST_NONE, len);
                Cast(f1, bf1, RoundMode::CAST_NONE, len);
                PipeBarrier<PIPE_V>();

                Adds(f0, f0, 1.0f, len);
                Adds(f2, resRow[off], negMean, len);
                PipeBarrier<PIPE_V>();
                Muls(f2, f2, rstd, len);
                PipeBarrier<PIPE_V>();
                Mul(f2, f2, f0, len);
                PipeBarrier<PIPE_V>();
                Add(f2, f2, f1, len);
                PipeBarrier<PIPE_V>();

                Cast(bfOut, f2, RoundMode::CAST_RINT, len);
                PipeBarrier<PIPE_ALL>();
                DataCopy(modOutGm[rowBase + off], bfOut, len);
                PipeBarrier<PIPE_ALL>();
            }
        }
    }

private:
    TPipe pipe;
    TBuf<TPosition::VECCALC> bf0Buf, bf1Buf, bf2Buf, bfOutBuf;
    TBuf<TPosition::VECCALC> f0Buf, f1Buf, f2Buf, workBuf, resRowBuf;
    GlobalTensor<bfloat16_t> xGm, resGm, gateGm, scaleGm, shiftGm, modOutGm, resOutGm;
    int64_t B, S, D;
    float eps;
};

extern "C" __global__ __aicore__ void dit_adaln_modulate_kernel(
    GM_ADDR x, GM_ADDR residual, GM_ADDR gate_msa, GM_ADDR scale, GM_ADDR shift,
    GM_ADDR mod_out, GM_ADDR res_out,
    int64_t B, int64_t S, int64_t D, float eps) {
    DitAdalnModulateOracle op;
    op.Init(x, residual, gate_msa, scale, shift, mod_out, res_out, B, S, D, eps);
    op.Process();
}

void launch_dit_adaln_modulate(
    uint32_t blockDim, void* stream,
    void* x, void* residual, void* gate_msa, void* scale, void* shift,
    void* mod_out, void* res_out,
    int64_t B, int64_t S, int64_t D, float eps) {
    dit_adaln_modulate_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(x), reinterpret_cast<uint8_t*>(residual),
        reinterpret_cast<uint8_t*>(gate_msa), reinterpret_cast<uint8_t*>(scale),
        reinterpret_cast<uint8_t*>(shift), reinterpret_cast<uint8_t*>(mod_out),
        reinterpret_cast<uint8_t*>(res_out), B, S, D, eps);
}

KERNEL_EOF

cat << 'SOL_EOF' > solution.py
import torch
import torch_npu
import c2a_ext

def dit_adaln_modulate(
    x: torch.Tensor,
    residual: torch.Tensor,
    gate_msa: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    return c2a_ext.dit_adaln_modulate(
        x.contiguous(), residual.contiguous(), gate_msa.contiguous(),
        scale.contiguous(), shift.contiguous(), float(eps),
    )

SOL_EOF

bash build.sh
python3 dev_bench.py
