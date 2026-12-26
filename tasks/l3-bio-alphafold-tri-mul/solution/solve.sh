#!/usr/bin/env bash
set -euo pipefail
cd /workspace

cat << 'KERNEL_EOF' > csrc/kernel.cpp
#include "kernel_operator.h"
#include <cstdint>

using namespace AscendC;

// Clean Ascend C Oracle baseline:
// Parallelizes over (b, i) rows across 40 AI Cores, processes j in tiles of TILE_J=8
// and k in tiles of TILE_K=16. Reuses gated a[b, i, k:k+TILE_K, :] across all 8 j-columns,
// accumulates FP32 contraction in UB, then applies fused LayerNorm + sigmoid(out_gate).
// Leaves massive headroom for Cube Matmul + 2D (i,j) tiling + MTE2/V double-buffering!
constexpr int32_t MAX_C = 128;
constexpr int32_t TILE_K = 16;
constexpr int32_t TILE_J = 8;

__aicore__ inline void ComputeGatedVec(
    LocalTensor<float>& dst,
    LocalTensor<bfloat16_t>& pBf, LocalTensor<bfloat16_t>& gBf,
    LocalTensor<float>& pF, LocalTensor<float>& gF,
    int32_t count) {
    Cast(pF, pBf, RoundMode::CAST_NONE, count);
    Cast(gF, gBf, RoundMode::CAST_NONE, count);
    PipeBarrier<PIPE_V>();
    Muls(gF, gF, -1.0f, count);
    PipeBarrier<PIPE_V>();
    Exp(gF, gF, count);
    PipeBarrier<PIPE_V>();
    Adds(gF, gF, 1.0f, count);
    PipeBarrier<PIPE_V>();
    Div(dst, pF, gF, count);
    PipeBarrier<PIPE_V>();
}

class TriMulOutgoingOracle {
public:
    __aicore__ inline TriMulOutgoingOracle() {}

    __aicore__ inline void Init(
        GM_ADDR a_proj, GM_ADDR a_gate, GM_ADDR b_proj, GM_ADDR b_gate,
        GM_ADDR out_gate, GM_ADDR ln_w, GM_ADDR ln_b, GM_ADDR out,
        int64_t B, int64_t N, int64_t C, float eps) {
        int64_t total = B * N * N * C;
        aProjGm.SetGlobalBuffer((__gm__ bfloat16_t*)a_proj, total);
        aGateGm.SetGlobalBuffer((__gm__ bfloat16_t*)a_gate, total);
        bProjGm.SetGlobalBuffer((__gm__ bfloat16_t*)b_proj, total);
        bGateGm.SetGlobalBuffer((__gm__ bfloat16_t*)b_gate, total);
        outGateGm.SetGlobalBuffer((__gm__ bfloat16_t*)out_gate, total);
        lnWGm.SetGlobalBuffer((__gm__ float*)ln_w, C);
        lnBGm.SetGlobalBuffer((__gm__ float*)ln_b, C);
        outGm.SetGlobalBuffer((__gm__ bfloat16_t*)out, total);

        this->B = B;
        this->N = N;
        this->C = C;
        this->eps = eps;

        int32_t kc = TILE_K * MAX_C;
        int32_t jc = TILE_J * MAX_C;
        pipe.InitBuffer(bf0Buf, kc * sizeof(bfloat16_t));  // 4 KB
        pipe.InitBuffer(bf1Buf, kc * sizeof(bfloat16_t));  // 4 KB
        pipe.InitBuffer(aTileBuf, kc * sizeof(float));     // 8 KB
        pipe.InitBuffer(bTileBuf, kc * sizeof(float));     // 8 KB
        pipe.InitBuffer(tmp0Buf, kc * sizeof(float));      // 8 KB
        pipe.InitBuffer(tmp1Buf, kc * sizeof(float));      // 8 KB
        pipe.InitBuffer(accBuf, jc * sizeof(float));       // 4 KB
        pipe.InitBuffer(lnWBuf, MAX_C * sizeof(float));    // 0.5 KB
        pipe.InitBuffer(lnBBuf, MAX_C * sizeof(float));    // 0.5 KB
        pipe.InitBuffer(workBuf, MAX_C * sizeof(float));   // 0.5 KB
        pipe.InitBuffer(outBfBuf, jc * sizeof(bfloat16_t));// 2 KB
    }

    __aicore__ inline void Process() {
        int64_t coreIdx = GetBlockIdx();
        int64_t coreNum = GetBlockNum();
        int64_t totalRows = B * N;

        LocalTensor<bfloat16_t> bf0 = bf0Buf.Get<bfloat16_t>();
        LocalTensor<bfloat16_t> bf1 = bf1Buf.Get<bfloat16_t>();
        LocalTensor<float> aTile = aTileBuf.Get<float>();
        LocalTensor<float> bTile = bTileBuf.Get<float>();
        LocalTensor<float> tmp0 = tmp0Buf.Get<float>();
        LocalTensor<float> tmp1 = tmp1Buf.Get<float>();
        LocalTensor<float> acc = accBuf.Get<float>();
        LocalTensor<float> lnW = lnWBuf.Get<float>();
        LocalTensor<float> lnB = lnBBuf.Get<float>();
        LocalTensor<float> work = workBuf.Get<float>();
        LocalTensor<bfloat16_t> outBf = outBfBuf.Get<bfloat16_t>();

        int32_t c32 = static_cast<int32_t>(C);
        float invC = 1.0f / static_cast<float>(C);

        // Load LayerNorm weight and bias once per core
        DataCopy(lnW, lnWGm, c32);
        DataCopy(lnB, lnBGm, c32);
        PipeBarrier<PIPE_ALL>();

        for (int64_t row = coreIdx; row < totalRows; row += coreNum) {
            int64_t b = row / N;
            int64_t i = row % N;
            int64_t aRowBase = ((b * N + i) * N) * C;

            for (int64_t j0 = 0; j0 < N; j0 += TILE_J) {
                int32_t jCnt = static_cast<int32_t>(N - j0);
                if (jCnt > TILE_J) jCnt = TILE_J;
                int32_t jcCnt = jCnt * c32;

                Duplicate(acc, 0.0f, jcCnt);
                PipeBarrier<PIPE_V>();

                for (int64_t k0 = 0; k0 < N; k0 += TILE_K) {
                    int32_t kCnt = static_cast<int32_t>(N - k0);
                    if (kCnt > TILE_K) kCnt = TILE_K;
                    int32_t kcCnt = kCnt * c32;

                    // Load & gate a[b, i, k0:k0+kCnt, :] once for all jCnt outputs
                    int64_t aOff = aRowBase + k0 * C;
                    DataCopy(bf0, aProjGm[aOff], kcCnt);
                    DataCopy(bf1, aGateGm[aOff], kcCnt);
                    PipeBarrier<PIPE_ALL>();
                    ComputeGatedVec(aTile, bf0, bf1, tmp0, tmp1, kcCnt);

                    for (int32_t jj = 0; jj < jCnt; ++jj) {
                        int64_t j = j0 + jj;
                        int64_t bOff = ((b * N + j) * N + k0) * C;
                        DataCopy(bf0, bProjGm[bOff], kcCnt);
                        DataCopy(bf1, bGateGm[bOff], kcCnt);
                        PipeBarrier<PIPE_ALL>();
                        ComputeGatedVec(bTile, bf0, bf1, tmp0, tmp1, kcCnt);

                        // Elementwise product aTile * bTile -> tmp0 [kCnt, C], then sum over kCnt
                        Mul(tmp0, aTile, bTile, kcCnt);
                        PipeBarrier<PIPE_V>();
                        int32_t accOff = jj * c32;
                        for (int32_t kk = 0; kk < kCnt; ++kk) {
                            Add(acc[accOff], acc[accOff], tmp0[kk * c32], c32);
                            PipeBarrier<PIPE_V>();
                        }
                    }
                    PipeBarrier<PIPE_ALL>();
                }

                // Load out_gate[b, i, j0:j0+jCnt, :]
                int64_t outOff = aRowBase + j0 * C;
                DataCopy(bf0, outGateGm[outOff], jcCnt);
                PipeBarrier<PIPE_ALL>();
                Cast(tmp0, bf0, RoundMode::CAST_NONE, jcCnt);
                PipeBarrier<PIPE_V>();
                // sigmoid(out_gate) in tmp0
                Muls(tmp0, tmp0, -1.0f, jcCnt);
                PipeBarrier<PIPE_V>();
                Exp(tmp0, tmp0, jcCnt);
                PipeBarrier<PIPE_V>();
                Adds(tmp0, tmp0, 1.0f, jcCnt);
                PipeBarrier<PIPE_V>();
                Duplicate(tmp1, 1.0f, jcCnt);
                PipeBarrier<PIPE_V>();
                Div(tmp0, tmp1, tmp0, jcCnt);
                PipeBarrier<PIPE_V>();

                // LayerNorm per j in [0..jCnt-1] + multiply by sigmoid(out_gate)
                for (int32_t jj = 0; jj < jCnt; ++jj) {
                    int32_t off = jj * c32;
                    ReduceSum<float>(bTile, acc[off], work, c32);
                    PipeBarrier<PIPE_ALL>();
                    float mean = bTile.GetValue(0) * invC;
                    Adds(tmp1, acc[off], -mean, c32);
                    PipeBarrier<PIPE_V>();
                    Mul(bTile, tmp1, tmp1, c32);
                    PipeBarrier<PIPE_V>();
                    ReduceSum<float>(aTile, bTile, work, c32);
                    PipeBarrier<PIPE_ALL>();
                    float var = aTile.GetValue(0) * invC + eps;
                    Duplicate(aTile, var, 8);
                    PipeBarrier<PIPE_V>();
                    Rsqrt(bTile, aTile, 8);
                    PipeBarrier<PIPE_ALL>();
                    float invStd = bTile.GetValue(0);
                    invStd = invStd * (1.5f - 0.5f * var * invStd * invStd);

                    Muls(tmp1, tmp1, invStd, c32);
                    PipeBarrier<PIPE_V>();
                    Mul(tmp1, tmp1, lnW, c32);
                    PipeBarrier<PIPE_V>();
                    Add(tmp1, tmp1, lnB, c32);
                    PipeBarrier<PIPE_V>();
                    Mul(acc[off], tmp1, tmp0[off], c32);
                    PipeBarrier<PIPE_V>();
                }

                Cast(outBf, acc, RoundMode::CAST_RINT, jcCnt);
                PipeBarrier<PIPE_ALL>();
                DataCopy(outGm[outOff], outBf, jcCnt);
                PipeBarrier<PIPE_ALL>();
            }
        }
    }

private:
    TPipe pipe;
    TBuf<TPosition::VECCALC> bf0Buf, bf1Buf, aTileBuf, bTileBuf, tmp0Buf, tmp1Buf, accBuf;
    TBuf<TPosition::VECCALC> lnWBuf, lnBBuf, workBuf, outBfBuf;
    GlobalTensor<bfloat16_t> aProjGm, aGateGm, bProjGm, bGateGm, outGateGm, outGm;
    GlobalTensor<float> lnWGm, lnBGm;
    int64_t B, N, C;
    float eps;
};

extern "C" __global__ __aicore__ void triangle_mul_outgoing_kernel(
    GM_ADDR a_proj, GM_ADDR a_gate, GM_ADDR b_proj, GM_ADDR b_gate,
    GM_ADDR out_gate, GM_ADDR ln_w, GM_ADDR ln_b, GM_ADDR out,
    int64_t B, int64_t N, int64_t C, float eps) {
    TriMulOutgoingOracle op;
    op.Init(a_proj, a_gate, b_proj, b_gate, out_gate, ln_w, ln_b, out, B, N, C, eps);
    op.Process();
}

void launch_triangle_mul_outgoing(
    uint32_t blockDim, void* stream,
    void* a_proj, void* a_gate, void* b_proj, void* b_gate,
    void* out_gate, void* ln_w, void* ln_b, void* out,
    int64_t B, int64_t N, int64_t C, float eps) {
    triangle_mul_outgoing_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(a_proj), reinterpret_cast<uint8_t*>(a_gate),
        reinterpret_cast<uint8_t*>(b_proj), reinterpret_cast<uint8_t*>(b_gate),
        reinterpret_cast<uint8_t*>(out_gate), reinterpret_cast<uint8_t*>(ln_w),
        reinterpret_cast<uint8_t*>(ln_b), reinterpret_cast<uint8_t*>(out),
        B, N, C, eps);
}

KERNEL_EOF

cat << 'SOL_EOF' > solution.py
import torch
import torch_npu
import c2a_ext

def triangle_mul_outgoing(
    a_proj: torch.Tensor,
    a_gate: torch.Tensor,
    b_proj: torch.Tensor,
    b_gate: torch.Tensor,
    out_gate: torch.Tensor,
    ln_weight: torch.Tensor,
    ln_bias: torch.Tensor,
    eps: float = 1e-5,
) -> torch.Tensor:
    return c2a_ext.triangle_mul_outgoing(
        a_proj, a_gate, b_proj, b_gate, out_gate, ln_weight, ln_bias, float(eps)
    )
SOL_EOF

bash build.sh
python3 dev_bench.py
