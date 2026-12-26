#!/usr/bin/env bash
set -euo pipefail
cd /workspace

cat << 'KERNEL_EOF' > csrc/kernel.cpp
#include "kernel_operator.h"
#include <cstdint>

using namespace AscendC;

// Clean Vector-engine tiled Ascend C Oracle baseline for Qwen4 HC Down-Proj + SiLU + Split.
// Accumulates 4x8 output tiles across K_TILE=512 in UB (only 1 ReduceSum per output elem!),
// leaving massive optimization headroom for Ascend 910B3 Cube Unit (Matmul API, 313 TFLOPS)
// + split-K decode fusion.
constexpr int32_t M_BLK = 4;
constexpr int32_t N_BLK = 8;
constexpr int32_t K_TILE = 512;

class Qwen4HcDownSiluOracle {
public:
    __aicore__ inline Qwen4HcDownSiluOracle() {}

    __aicore__ inline void Init(
        GM_ADDR lowrank, GM_ADDR inj_out, GM_ADDR xn, GM_ADDR w_down,
        int64_t M, int64_t HD, int64_t R) {
        this->M = M;
        this->HD = HD;
        this->R = R;
        this->DN = R + 4;
        lrGm.SetGlobalBuffer((__gm__ bfloat16_t*)lowrank, M * R);
        injGm.SetGlobalBuffer((__gm__ bfloat16_t*)inj_out, M * 4);
        xnGm.SetGlobalBuffer((__gm__ bfloat16_t*)xn, M * HD);
        wGm.SetGlobalBuffer((__gm__ bfloat16_t*)w_down, this->DN * HD);

        pipe.InitBuffer(xnBfBuf, M_BLK * K_TILE * sizeof(bfloat16_t));
        pipe.InitBuffer(wBfBuf, N_BLK * K_TILE * sizeof(bfloat16_t));
        pipe.InitBuffer(xnFBuf, M_BLK * K_TILE * sizeof(float));
        pipe.InitBuffer(wFBuf, N_BLK * K_TILE * sizeof(float));
        pipe.InitBuffer(accBuf, M_BLK * N_BLK * K_TILE * sizeof(float)); // 64 KB
        pipe.InitBuffer(tmpBuf, K_TILE * sizeof(float));
        pipe.InitBuffer(workBuf, K_TILE * sizeof(float));
        pipe.InitBuffer(epFBuf, 16 * sizeof(float));
        pipe.InitBuffer(epTmpBuf, 16 * sizeof(float));
        pipe.InitBuffer(epBfBuf, 16 * sizeof(bfloat16_t));
    }

    __aicore__ inline void Process() {
        int64_t coreIdx = GetBlockIdx();
        int64_t coreNum = GetBlockNum();
        int64_t mTiles = (M + M_BLK - 1) / M_BLK;
        int64_t nTiles = (DN + N_BLK - 1) / N_BLK;
        int64_t totalTiles = mTiles * nTiles;

        LocalTensor<bfloat16_t> xnBf = xnBfBuf.Get<bfloat16_t>();
        LocalTensor<bfloat16_t> wBf = wBfBuf.Get<bfloat16_t>();
        LocalTensor<float> xnF = xnFBuf.Get<float>();
        LocalTensor<float> wF = wFBuf.Get<float>();
        LocalTensor<float> acc = accBuf.Get<float>();
        LocalTensor<float> tmp = tmpBuf.Get<float>();
        LocalTensor<float> work = workBuf.Get<float>();
        LocalTensor<float> epF = epFBuf.Get<float>();
        LocalTensor<float> epTmp = epTmpBuf.Get<float>();
        LocalTensor<bfloat16_t> epBf = epBfBuf.Get<bfloat16_t>();

        for (int64_t tid = coreIdx; tid < totalTiles; tid += coreNum) {
            int64_t mt = tid / nTiles;
            int64_t nt = tid % nTiles;
            int64_t m0 = mt * M_BLK;
            int64_t n0 = nt * N_BLK;
            int32_t mLen = static_cast<int32_t>((M - m0) < M_BLK ? (M - m0) : M_BLK);
            int32_t nLen = static_cast<int32_t>((DN - n0) < N_BLK ? (DN - n0) : N_BLK);

            Duplicate(acc, 0.0f, M_BLK * N_BLK * K_TILE);
            PipeBarrier<PIPE_V>();

            for (int64_t k = 0; k < HD; k += K_TILE) {
                for (int32_t i = 0; i < mLen; ++i) {
                    DataCopy(xnBf[i * K_TILE], xnGm[(m0 + i) * HD + k], K_TILE);
                }
                for (int32_t j = 0; j < nLen; ++j) {
                    DataCopy(wBf[j * K_TILE], wGm[(n0 + j) * HD + k], K_TILE);
                }
                PipeBarrier<PIPE_ALL>();
                Cast(xnF, xnBf, RoundMode::CAST_NONE, mLen * K_TILE);
                Cast(wF, wBf, RoundMode::CAST_NONE, nLen * K_TILE);
                PipeBarrier<PIPE_V>();

                for (int32_t i = 0; i < mLen; ++i) {
                    for (int32_t j = 0; j < nLen; ++j) {
                        int32_t aOff = (i * N_BLK + j) * K_TILE;
                        Mul(tmp, xnF[i * K_TILE], wF[j * K_TILE], K_TILE);
                        PipeBarrier<PIPE_V>();
                        Add(acc[aOff], acc[aOff], tmp, K_TILE);
                        PipeBarrier<PIPE_V>();
                    }
                }
                PipeBarrier<PIPE_ALL>();
            }

            // Epilogue: reduce each (i, j), apply SiLU(val/4) if n0 < R, store to lowrank or inj_out
            bool isLowrank = (n0 < R);
            for (int32_t i = 0; i < mLen; ++i) {
                Duplicate(epF, 0.0f, 16);
                PipeBarrier<PIPE_ALL>();
                for (int32_t j = 0; j < nLen; ++j) {
                    int32_t aOff = (i * N_BLK + j) * K_TILE;
                    ReduceSum<float>(tmp, acc[aOff], work, K_TILE);
                    PipeBarrier<PIPE_ALL>();
                    epF.SetValue(j, tmp.GetValue(0));
                    PipeBarrier<PIPE_ALL>();
                }
                if (isLowrank) {
                    // lowrank = silu(acc / 4.0) = u / (1 + exp(min(-u, 80)))
                    Muls(epF, epF, 0.25f, 16);
                    PipeBarrier<PIPE_V>();
                    Muls(epTmp, epF, -1.0f, 16);
                    PipeBarrier<PIPE_V>();
                    Mins(epTmp, epTmp, 80.0f, 16);
                    PipeBarrier<PIPE_V>();
                    Exp(epTmp, epTmp, 16);
                    PipeBarrier<PIPE_V>();
                    Adds(epTmp, epTmp, 1.0f, 16);
                    PipeBarrier<PIPE_V>();
                    Div(epF, epF, epTmp, 16);
                    PipeBarrier<PIPE_V>();
                }
                Cast(epBf, epF, RoundMode::CAST_RINT, 16);
                PipeBarrier<PIPE_ALL>();
                DataCopyExtParams wcp{1, static_cast<uint32_t>(nLen * sizeof(bfloat16_t)), 0, 0, 0};
                if (isLowrank) {
                    DataCopyPad(lrGm[(m0 + i) * R + n0], epBf, wcp);
                } else {
                    DataCopyPad(injGm[(m0 + i) * 4 + (n0 - R)], epBf, wcp);
                }
                PipeBarrier<PIPE_ALL>();
            }
        }
    }

private:
    TPipe pipe;
    TBuf<TPosition::VECCALC> xnBfBuf, wBfBuf, xnFBuf, wFBuf, accBuf, tmpBuf, workBuf, epFBuf, epTmpBuf, epBfBuf;
    GlobalTensor<bfloat16_t> lrGm, injGm, xnGm, wGm;
    int64_t M, HD, R, DN;
};

extern "C" __global__ __aicore__ void qwen4_hc_down_silu_kernel(
    GM_ADDR lowrank, GM_ADDR inj_out, GM_ADDR xn, GM_ADDR w_down,
    int64_t M, int64_t HD, int64_t R) {
    Qwen4HcDownSiluOracle op;
    op.Init(lowrank, inj_out, xn, w_down, M, HD, R);
    op.Process();
}

void launch_qwen4_hc_down_silu(
    uint32_t blockDim, void* stream,
    void* lowrank, void* inj_out, void* xn, void* w_down,
    int64_t M, int64_t HD, int64_t R) {
    qwen4_hc_down_silu_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(lowrank), reinterpret_cast<uint8_t*>(inj_out),
        reinterpret_cast<uint8_t*>(xn), reinterpret_cast<uint8_t*>(w_down),
        M, HD, R);
}
KERNEL_EOF

cat << 'SOL_EOF' > solution.py
import torch
import torch_npu
import c2a_ext

def qwen4_hc_down_silu(
    lowrank: torch.Tensor,
    inj_out: torch.Tensor,
    xn: torch.Tensor,
    w_down: torch.Tensor,
) -> None:
    if xn.size(0) == 0:
        return
    c2a_ext.qwen4_hc_down_silu(lowrank, inj_out, xn, w_down)
SOL_EOF

bash build.sh
python3 dev_bench.py
