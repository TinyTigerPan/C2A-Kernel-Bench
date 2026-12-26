#!/usr/bin/env bash
set -euo pipefail
cd /workspace

cat << 'KERNEL_EOF' > csrc/kernel.cpp
#include "kernel_operator.h"
#include <cstdint>

using namespace AscendC;

// Ascend C Vectorized Across-Batch Thomas Tridiagonal Solver:
// Tiles batch dimension B in chunks of TILE_B=32 across 40 AI Cores.
// Streams N in chunks of CHUNK_N=32 via DataCopyPad into UB, transposes [curB, cnt] -> [cnt, 32],
// executes the entire forward elimination and backward substitution in pure 32-wide FP32
// vector intrinsics inside UB (cPrime[512][32], dPrime[512][32]), then transposes and stores x!
constexpr int32_t TILE_B = 32;
constexpr int32_t CHUNK_N = 32;
constexpr int32_t MAX_N = 512;

class BatchedThomasOracle {
public:
    __aicore__ inline BatchedThomasOracle() {}

    __aicore__ inline void Init(
        GM_ADDR dl, GM_ADDR d, GM_ADDR du, GM_ADDR rhs, GM_ADDR x,
        int32_t B, int32_t N) {
        int64_t total = static_cast<int64_t>(B) * N;
        dlGm.SetGlobalBuffer((__gm__ float*)dl, total);
        dGm.SetGlobalBuffer((__gm__ float*)d, total);
        duGm.SetGlobalBuffer((__gm__ float*)du, total);
        rhsGm.SetGlobalBuffer((__gm__ float*)rhs, total);
        xGm.SetGlobalBuffer((__gm__ float*)x, total);
        this->B = B;
        this->N = N;

        pipe.InitBuffer(cpBuf, MAX_N * TILE_B * sizeof(float));     // 64 KB
        pipe.InitBuffer(dpBuf, MAX_N * TILE_B * sizeof(float));     // 64 KB
        pipe.InitBuffer(rawBuf, TILE_B * CHUNK_N * sizeof(float));  //  4 KB
        pipe.InitBuffer(dlTBuf, CHUNK_N * TILE_B * sizeof(float));  //  4 KB
        pipe.InitBuffer(dTBuf,  CHUNK_N * TILE_B * sizeof(float));  //  4 KB
        pipe.InitBuffer(duTBuf, CHUNK_N * TILE_B * sizeof(float));  //  4 KB
        pipe.InitBuffer(rhsTBuf, CHUNK_N * TILE_B * sizeof(float)); //  4 KB
        pipe.InitBuffer(tmp0Buf, TILE_B * sizeof(float));
        pipe.InitBuffer(tmp1Buf, TILE_B * sizeof(float));
        pipe.InitBuffer(denBuf,  TILE_B * sizeof(float));
    }

    __aicore__ inline void LoadAndTransposeChunk(
        GlobalTensor<float>& srcGm, LocalTensor<float>& dstT, LocalTensor<float>& raw,
        int32_t b0, int32_t curB, int32_t i0, int32_t cnt, float padVal) {
        DataCopyExtParams cp{1, static_cast<uint32_t>(cnt * sizeof(float)), 0, 0, 0};
        DataCopyPadExtParams<float> pad{false, 0, 0, 0.0f};
        for (int32_t b = 0; b < curB; ++b) {
            int64_t off = static_cast<int64_t>(b0 + b) * N + i0;
            DataCopyPad(raw[b * CHUNK_N], srcGm[off], cp, pad);
        }
        PipeBarrier<PIPE_ALL>();
        for (int32_t k = 0; k < cnt; ++k) {
            for (int32_t b = 0; b < curB; ++b) {
                dstT.SetValue(k * TILE_B + b, raw.GetValue(b * CHUNK_N + k));
            }
            for (int32_t b = curB; b < TILE_B; ++b) {
                dstT.SetValue(k * TILE_B + b, padVal);
            }
        }
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void Process() {
        int32_t coreIdx = GetBlockIdx();
        int32_t coreNum = GetBlockNum();
        int32_t numTiles = (B + TILE_B - 1) / TILE_B;

        LocalTensor<float> cp   = cpBuf.Get<float>();
        LocalTensor<float> dp   = dpBuf.Get<float>();
        LocalTensor<float> raw  = rawBuf.Get<float>();
        LocalTensor<float> dlT  = dlTBuf.Get<float>();
        LocalTensor<float> dT   = dTBuf.Get<float>();
        LocalTensor<float> duT  = duTBuf.Get<float>();
        LocalTensor<float> rhsT = rhsTBuf.Get<float>();
        LocalTensor<float> tmp0 = tmp0Buf.Get<float>();
        LocalTensor<float> tmp1 = tmp1Buf.Get<float>();
        LocalTensor<float> den  = denBuf.Get<float>();

        for (int32_t tile = coreIdx; tile < numTiles; tile += coreNum) {
            int32_t b0 = tile * TILE_B;
            int32_t curB = (b0 + TILE_B <= B) ? TILE_B : (B - b0);

            // Forward sweep in chunks of CHUNK_N along N
            for (int32_t i0 = 0; i0 < N; i0 += CHUNK_N) {
                int32_t cnt = (i0 + CHUNK_N <= N) ? CHUNK_N : (N - i0);
                LoadAndTransposeChunk(dlGm,  dlT,  raw, b0, curB, i0, cnt, 0.0f);
                LoadAndTransposeChunk(dGm,   dT,   raw, b0, curB, i0, cnt, 1.0f);
                LoadAndTransposeChunk(duGm,  duT,  raw, b0, curB, i0, cnt, 0.0f);
                LoadAndTransposeChunk(rhsGm, rhsT, raw, b0, curB, i0, cnt, 0.0f);

                for (int32_t k = 0; k < cnt; ++k) {
                    int32_t i = i0 + k;
                    int32_t kOff = k * TILE_B;
                    int32_t iOff = i * TILE_B;
                    if (i == 0) {
                        if (N > 1) {
                            Div(cp[0], duT[0], dT[0], TILE_B);
                        } else {
                            Duplicate(cp[0], 0.0f, TILE_B);
                        }
                        Div(dp[0], rhsT[0], dT[0], TILE_B);
                        PipeBarrier<PIPE_V>();
                    } else {
                        int32_t prevOff = (i - 1) * TILE_B;
                        Mul(tmp0, dlT[kOff], cp[prevOff], TILE_B);
                        Mul(tmp1, dlT[kOff], dp[prevOff], TILE_B);
                        PipeBarrier<PIPE_V>();
                        Sub(den,  dT[kOff],   tmp0, TILE_B);
                        Sub(tmp1, rhsT[kOff], tmp1, TILE_B);
                        PipeBarrier<PIPE_V>();
                        if (i < N - 1) {
                            Div(cp[iOff], duT[kOff], den, TILE_B);
                        } else {
                            Duplicate(cp[iOff], 0.0f, TILE_B);
                        }
                        Div(dp[iOff], tmp1, den, TILE_B);
                        PipeBarrier<PIPE_V>();
                    }
                }
            }

            // Backward substitution in-place on dp (which becomes x)
            for (int32_t i = N - 2; i >= 0; --i) {
                int32_t iOff = i * TILE_B;
                int32_t nxtOff = (i + 1) * TILE_B;
                Mul(tmp0, cp[iOff], dp[nxtOff], TILE_B);
                PipeBarrier<PIPE_V>();
                Sub(dp[iOff], dp[iOff], tmp0, TILE_B);
                PipeBarrier<PIPE_V>();
            }
            PipeBarrier<PIPE_ALL>();

            // Transpose x back [cnt, curB] -> [curB, cnt] and store via DataCopyPad
            for (int32_t i0 = 0; i0 < N; i0 += CHUNK_N) {
                int32_t cnt = (i0 + CHUNK_N <= N) ? CHUNK_N : (N - i0);
                for (int32_t b = 0; b < curB; ++b) {
                    for (int32_t k = 0; k < cnt; ++k) {
                        raw.SetValue(b * CHUNK_N + k, dp.GetValue((i0 + k) * TILE_B + b));
                    }
                }
                PipeBarrier<PIPE_ALL>();
                DataCopyExtParams stCp{1, static_cast<uint32_t>(cnt * sizeof(float)), 0, 0, 0};
                for (int32_t b = 0; b < curB; ++b) {
                    int64_t off = static_cast<int64_t>(b0 + b) * N + i0;
                    DataCopyPad(xGm[off], raw[b * CHUNK_N], stCp);
                }
                PipeBarrier<PIPE_ALL>();
            }
        }
    }

private:
    TPipe pipe;
    TBuf<TPosition::VECCALC> cpBuf, dpBuf, rawBuf, dlTBuf, dTBuf, duTBuf, rhsTBuf, tmp0Buf, tmp1Buf, denBuf;
    GlobalTensor<float> dlGm, dGm, duGm, rhsGm, xGm;
    int32_t B, N;
};

extern "C" __global__ __aicore__ void batched_thomas_tridiag_kernel(
    GM_ADDR dl, GM_ADDR d, GM_ADDR du, GM_ADDR rhs, GM_ADDR x,
    int32_t B, int32_t N) {
    BatchedThomasOracle op;
    op.Init(dl, d, du, rhs, x, B, N);
    op.Process();
}

void launch_batched_thomas_tridiag(
    uint32_t blockDim, void* stream,
    void* dl, void* d, void* du, void* rhs, void* x,
    int32_t B, int32_t N) {
    batched_thomas_tridiag_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(dl), reinterpret_cast<uint8_t*>(d),
        reinterpret_cast<uint8_t*>(du), reinterpret_cast<uint8_t*>(rhs),
        reinterpret_cast<uint8_t*>(x), B, N);
}

KERNEL_EOF

cat << 'SOL_EOF' > solution.py
import torch
import torch_npu
import c2a_ext

def batched_thomas_tridiag(
    dl: torch.Tensor,
    d: torch.Tensor,
    du: torch.Tensor,
    rhs: torch.Tensor,
) -> torch.Tensor:
    return c2a_ext.batched_thomas_tridiag(dl, d, du, rhs)
SOL_EOF

bash build.sh
python3 dev_bench.py
