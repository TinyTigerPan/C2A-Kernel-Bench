#!/usr/bin/env bash
set -euo pipefail
cd /workspace

cat << 'KERNEL_EOF' > csrc/kernel.cpp
#include "kernel_operator.h"
#include <cstdint>

using namespace AscendC;

// Clean, genuine Ascend C 2-pass tiled Oracle baseline for Grouped SiLU-Gated RMSNorm.
// Leaves clear optimization headroom (1-pass UB caching, weight reuse, double-buffering).
constexpr int32_t TILE_G = 128;

class MambaSiluGateRmsNormOracle {
public:
    __aicore__ inline MambaSiluGateRmsNormOracle() {}

    __aicore__ inline void Init(
        GM_ADDR x, GM_ADDR z, GM_ADDR weight, GM_ADDR out,
        int64_t M, int64_t N, int64_t group_size, int32_t norm_before_gate, float eps) {
        xGm.SetGlobalBuffer((__gm__ bfloat16_t*)x, M * N);
        zGm.SetGlobalBuffer((__gm__ bfloat16_t*)z, M * N);
        wGm.SetGlobalBuffer((__gm__ bfloat16_t*)weight, N);
        outGm.SetGlobalBuffer((__gm__ bfloat16_t*)out, M * N);

        this->M = M;
        this->N = N;
        this->G = group_size;
        this->numGroups = N / group_size;
        this->normBeforeGate = norm_before_gate;
        this->eps = eps;

        pipe.InitBuffer(bxBuf, TILE_G * sizeof(bfloat16_t));
        pipe.InitBuffer(bzBuf, TILE_G * sizeof(bfloat16_t));
        pipe.InitBuffer(bwBuf, TILE_G * sizeof(bfloat16_t));
        pipe.InitBuffer(boutBuf, TILE_G * sizeof(bfloat16_t));
        pipe.InitBuffer(fxBuf, TILE_G * sizeof(float));
        pipe.InitBuffer(fzBuf, TILE_G * sizeof(float));
        pipe.InitBuffer(fwBuf, TILE_G * sizeof(float));
        pipe.InitBuffer(tmpBuf, TILE_G * sizeof(float));
        pipe.InitBuffer(workBuf, TILE_G * sizeof(float));
    }

    __aicore__ inline void ComputeSilu(LocalTensor<float>& dst, LocalTensor<float>& zf, LocalTensor<float>& tmp, int32_t len) {
        // silu(z) = z / (1 + exp(min(-z, 80.0)))
        Muls(tmp, zf, -1.0f, len);
        PipeBarrier<PIPE_V>();
        Mins(tmp, tmp, 80.0f, len);
        PipeBarrier<PIPE_V>();
        Exp(tmp, tmp, len);
        PipeBarrier<PIPE_V>();
        Adds(tmp, tmp, 1.0f, len);
        PipeBarrier<PIPE_V>();
        Div(dst, zf, tmp, len);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void Process() {
        int64_t coreIdx = GetBlockIdx();
        int64_t coreNum = GetBlockNum();
        int64_t totalGroups = M * numGroups;

        LocalTensor<bfloat16_t> bx = bxBuf.Get<bfloat16_t>();
        LocalTensor<bfloat16_t> bz = bzBuf.Get<bfloat16_t>();
        LocalTensor<bfloat16_t> bw = bwBuf.Get<bfloat16_t>();
        LocalTensor<bfloat16_t> bout = boutBuf.Get<bfloat16_t>();
        LocalTensor<float> fx = fxBuf.Get<float>();
        LocalTensor<float> fz = fzBuf.Get<float>();
        LocalTensor<float> fw = fwBuf.Get<float>();
        LocalTensor<float> tmp = tmpBuf.Get<float>();
        LocalTensor<float> work = workBuf.Get<float>();

        for (int64_t gid = coreIdx; gid < totalGroups; gid += coreNum) {
            int64_t m = gid / numGroups;
            int64_t g = gid % numGroups;
            int64_t baseOff = m * N + g * G;
            int64_t wBase = g * G;

            // Pass 1: compute sum of squares
            float sqSum = 0.0f;
            for (int64_t off = 0; off < G; off += TILE_G) {
                int32_t len = static_cast<int32_t>((G - off) < TILE_G ? (G - off) : TILE_G);
                DataCopy(bx, xGm[baseOff + off], len);
                if (!normBeforeGate) {
                    DataCopy(bz, zGm[baseOff + off], len);
                }
                PipeBarrier<PIPE_ALL>();
                Cast(fx, bx, RoundMode::CAST_NONE, len);
                if (!normBeforeGate) {
                    Cast(fz, bz, RoundMode::CAST_NONE, len);
                    PipeBarrier<PIPE_V>();
                    ComputeSilu(fw, fz, tmp, len);
                    Mul(fx, fx, fw, len);
                }
                PipeBarrier<PIPE_V>();
                Mul(tmp, fx, fx, len);
                PipeBarrier<PIPE_V>();
                ReduceSum<float>(fw, tmp, work, len);
                PipeBarrier<PIPE_ALL>();
                sqSum += fw.GetValue(0);
                PipeBarrier<PIPE_ALL>();
            }

            float meanSq = sqSum / static_cast<float>(G) + eps;
            Duplicate(fx, meanSq, 8);
            PipeBarrier<PIPE_V>();
            Rsqrt(fz, fx, 8);
            PipeBarrier<PIPE_ALL>();
            float rstd = fz.GetValue(0);
            rstd = rstd * (1.5f - 0.5f * meanSq * rstd * rstd);
            PipeBarrier<PIPE_ALL>();

            // Pass 2: normalize, scale by weight and gate, store
            for (int64_t off = 0; off < G; off += TILE_G) {
                int32_t len = static_cast<int32_t>((G - off) < TILE_G ? (G - off) : TILE_G);
                DataCopy(bx, xGm[baseOff + off], len);
                DataCopy(bz, zGm[baseOff + off], len);
                DataCopy(bw, wGm[wBase + off], len);
                PipeBarrier<PIPE_ALL>();
                Cast(fx, bx, RoundMode::CAST_NONE, len);
                Cast(fz, bz, RoundMode::CAST_NONE, len);
                PipeBarrier<PIPE_V>();
                ComputeSilu(fw, fz, tmp, len); // fw = silu(z)
                Mul(fx, fx, fw, len);          // fx = x * silu(z)
                PipeBarrier<PIPE_V>();
                Cast(fw, bw, RoundMode::CAST_NONE, len);
                PipeBarrier<PIPE_V>();
                Muls(fx, fx, rstd, len);
                PipeBarrier<PIPE_V>();
                Mul(fx, fx, fw, len);
                PipeBarrier<PIPE_V>();
                Cast(bout, fx, RoundMode::CAST_RINT, len);
                PipeBarrier<PIPE_ALL>();
                DataCopy(outGm[baseOff + off], bout, len);
                PipeBarrier<PIPE_ALL>();
            }
        }
    }

private:
    TPipe pipe;
    TBuf<TPosition::VECCALC> bxBuf, bzBuf, bwBuf, boutBuf;
    TBuf<TPosition::VECCALC> fxBuf, fzBuf, fwBuf, tmpBuf, workBuf;
    GlobalTensor<bfloat16_t> xGm, zGm, wGm, outGm;
    int64_t M, N, G, numGroups;
    int32_t normBeforeGate;
    float eps;
};

extern "C" __global__ __aicore__ void mamba_silu_gate_rmsnorm_kernel(
    GM_ADDR x, GM_ADDR z, GM_ADDR weight, GM_ADDR out,
    int64_t M, int64_t N, int64_t group_size,
    int32_t norm_before_gate, float eps) {
    MambaSiluGateRmsNormOracle op;
    op.Init(x, z, weight, out, M, N, group_size, norm_before_gate, eps);
    op.Process();
}

void launch_mamba_silu_gate_rmsnorm(
    uint32_t blockDim, void* stream,
    void* x, void* z, void* weight, void* out,
    int64_t M, int64_t N, int64_t group_size,
    int32_t norm_before_gate, float eps) {
    mamba_silu_gate_rmsnorm_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(x), reinterpret_cast<uint8_t*>(z),
        reinterpret_cast<uint8_t*>(weight), reinterpret_cast<uint8_t*>(out),
        M, N, group_size, norm_before_gate, eps);
}
KERNEL_EOF

cat << 'SOL_EOF' > solution.py
import torch
import torch_npu
import c2a_ext

def mamba_silu_gate_rmsnorm(
    x: torch.Tensor,
    z: torch.Tensor,
    weight: torch.Tensor,
    out: torch.Tensor,
    group_size: int,
    norm_before_gate: bool = True,
    eps: float = 1e-6,
) -> None:
    if x.size(0) == 0:
        return
    c2a_ext.mamba_silu_gate_rmsnorm(
        x, z, weight, out, int(group_size), bool(norm_before_gate), float(eps)
    )
SOL_EOF

bash build.sh
python3 dev_bench.py
