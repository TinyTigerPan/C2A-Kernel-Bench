#!/usr/bin/env bash
set -euo pipefail
cd /workspace

cat << 'KERNEL_EOF' > csrc/kernel.cpp
#include "kernel_operator.h"
#include <cstdint>

using namespace AscendC;

// Genuine Ascend C Oracle baseline: holds 64x64 FP32 state resident in UB across
// the entire sequence S, vectorizing state decay (Muls), rank-1 update (Axpy),
// state-C contraction (Mul + WholeReduceSum), and skip connection in UB.
// Leaves massive Cube (MatMul) SSD chunk-dual optimization headroom for agents!
constexpr int32_t MAX_D = 64;
constexpr int32_t T_BLK = 16;

class Mamba2SsdOracle {
public:
    __aicore__ inline Mamba2SsdOracle() {}

    __aicore__ inline void Init(
        GM_ADDR x, GM_ADDR dt, GM_ADDR A, GM_ADDR B_mat, GM_ADDR C_mat, GM_ADDR D_skip,
        GM_ADDR y, GM_ADDR final_state,
        int32_t B, int32_t S, int32_t H, int32_t G, int32_t P, int32_t N_st) {
        this->B = B;
        this->S = S;
        this->H = H;
        this->G = G;
        this->P = P;
        this->N_st = N_st;
        this->hpg = H / G;

        int64_t xLen = static_cast<int64_t>(B) * S * H * P;
        int64_t dtLen = static_cast<int64_t>(B) * S * H;
        int64_t bcLen = static_cast<int64_t>(B) * S * G * N_st;
        int64_t fsLen = static_cast<int64_t>(B) * H * P * N_st;

        xGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(x), xLen > 0 ? xLen : 1);
        dtGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(dt), dtLen > 0 ? dtLen : 1);
        aGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(A), H > 0 ? H : 1);
        bGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(B_mat), bcLen > 0 ? bcLen : 1);
        cGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(C_mat), bcLen > 0 ? bcLen : 1);
        dGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(D_skip), H > 0 ? H : 1);
        yGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(y), xLen > 0 ? xLen : 1);
        fsGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(final_state), fsLen > 0 ? fsLen : 1);

        pipe.InitBuffer(hStateBuf, MAX_D * MAX_D * sizeof(float));
        pipe.InitBuffer(tmpMatBuf, MAX_D * MAX_D * sizeof(float));
        pipe.InitBuffer(xBf16Buf, T_BLK * MAX_D * sizeof(bfloat16_t));
        pipe.InitBuffer(bBf16Buf, T_BLK * MAX_D * sizeof(bfloat16_t));
        pipe.InitBuffer(cBf16Buf, T_BLK * MAX_D * sizeof(bfloat16_t));
        pipe.InitBuffer(yBf16Buf, T_BLK * MAX_D * sizeof(bfloat16_t));
        pipe.InitBuffer(xF32Buf, T_BLK * MAX_D * sizeof(float));
        pipe.InitBuffer(bF32Buf, T_BLK * MAX_D * sizeof(float));
        pipe.InitBuffer(cF32Buf, T_BLK * MAX_D * sizeof(float));
        pipe.InitBuffer(yF32Buf, T_BLK * MAX_D * sizeof(float));
        pipe.InitBuffer(dtVecBuf, MAX_D * sizeof(float));
        pipe.InitBuffer(dAInBuf, MAX_D * sizeof(float));
        pipe.InitBuffer(dAVecBuf, MAX_D * sizeof(float));
        pipe.InitBuffer(xScaledBuf, MAX_D * sizeof(float));
        pipe.InitBuffer(scalarTmpBuf, 32);
    }

    __aicore__ inline void Process() {
        int32_t coreIdx = static_cast<int32_t>(GetBlockIdx());
        int32_t numCores = static_cast<int32_t>(GetBlockNum());
        int32_t totalTasks = B * H;

        LocalTensor<float> hState = hStateBuf.Get<float>();
        LocalTensor<float> tmpMat = tmpMatBuf.Get<float>();
        LocalTensor<bfloat16_t> xBf16 = xBf16Buf.Get<bfloat16_t>();
        LocalTensor<bfloat16_t> bBf16 = bBf16Buf.Get<bfloat16_t>();
        LocalTensor<bfloat16_t> cBf16 = cBf16Buf.Get<bfloat16_t>();
        LocalTensor<bfloat16_t> yBf16 = yBf16Buf.Get<bfloat16_t>();
        LocalTensor<float> xF32 = xF32Buf.Get<float>();
        LocalTensor<float> bF32 = bF32Buf.Get<float>();
        LocalTensor<float> cF32 = cF32Buf.Get<float>();
        LocalTensor<float> yF32 = yF32Buf.Get<float>();
        LocalTensor<float> dtVec = dtVecBuf.Get<float>();
        LocalTensor<float> dAIn = dAInBuf.Get<float>();
        LocalTensor<float> dAVec = dAVecBuf.Get<float>();
        LocalTensor<float> xScaled = xScaledBuf.Get<float>();
        LocalTensor<float> scalarTmp = scalarTmpBuf.Get<float>();

        DataCopyExtParams cp1F32{1, sizeof(float), 0, 0, 0};
        DataCopyPadExtParams<float> padF32{false, 0, 0, 0};
        DataCopyPadExtParams<bfloat16_t> padBf16{false, 0, 0, 0};
        DataCopyExtParams cpP{1, static_cast<uint32_t>(P * sizeof(bfloat16_t)), 0, 0, 0};
        DataCopyExtParams cpN{1, static_cast<uint32_t>(N_st * sizeof(bfloat16_t)), 0, 0, 0};

        for (int32_t task = coreIdx; task < totalTasks; task += numCores) {
            int32_t b = task / H;
            int32_t h = task % H;
            int32_t g = h / hpg;

            DataCopyPad(scalarTmp, aGm[h], cp1F32, padF32);
            PipeBarrier<PIPE_ALL>();
            float aVal = scalarTmp.GetValue(0);

            DataCopyPad(scalarTmp, dGm[h], cp1F32, padF32);
            PipeBarrier<PIPE_ALL>();
            float dVal = scalarTmp.GetValue(0);

            Duplicate(hState, 0.0f, MAX_D * MAX_D);
            PipeBarrier<PIPE_ALL>();

            for (int32_t t0 = 0; t0 < S; t0 += T_BLK) {
                int32_t tLen = (t0 + T_BLK <= S) ? T_BLK : (S - t0);
                Duplicate(dtVec, 0.0f, MAX_D);
                if (P < MAX_D || N_st < MAX_D) {
                    Duplicate(xF32, 0.0f, T_BLK * MAX_D);
                    Duplicate(bF32, 0.0f, T_BLK * MAX_D);
                    Duplicate(cF32, 0.0f, T_BLK * MAX_D);
                }
                PipeBarrier<PIPE_ALL>();

                for (int32_t i = 0; i < tLen; ++i) {
                    int32_t t = t0 + i;
                    int64_t xOff = ((static_cast<int64_t>(b) * S + t) * H + h) * P;
                    int64_t bcOff = ((static_cast<int64_t>(b) * S + t) * G + g) * N_st;
                    int64_t dtOff = (static_cast<int64_t>(b) * S + t) * H + h;
                    DataCopyPad(xBf16[i * MAX_D], xGm[xOff], cpP, padBf16);
                    DataCopyPad(bBf16[i * MAX_D], bGm[bcOff], cpN, padBf16);
                    DataCopyPad(cBf16[i * MAX_D], cGm[bcOff], cpN, padBf16);
                    DataCopyPad(scalarTmp, dtGm[dtOff], cp1F32, padF32);
                    PipeBarrier<PIPE_ALL>();
                    dtVec.SetValue(i, scalarTmp.GetValue(0));
                }
                PipeBarrier<PIPE_ALL>();

                Cast(xF32, xBf16, RoundMode::CAST_NONE, tLen * MAX_D);
                Cast(bF32, bBf16, RoundMode::CAST_NONE, tLen * MAX_D);
                Cast(cF32, cBf16, RoundMode::CAST_NONE, tLen * MAX_D);
                Muls(dAIn, dtVec, aVal, MAX_D);
                PipeBarrier<PIPE_V>();
                Exp(dAVec, dAIn, MAX_D);
                PipeBarrier<PIPE_ALL>();

                for (int32_t i = 0; i < tLen; ++i) {
                    float dAt = dAVec.GetValue(i);
                    float dtt = dtVec.GetValue(i);

                    Muls(hState, hState, dAt, MAX_D * MAX_D);
                    Muls(xScaled, xF32[i * MAX_D], dtt, MAX_D);
                    PipeBarrier<PIPE_ALL>();

                    for (int32_t p = 0; p < P; ++p) {
                        float xp = xScaled.GetValue(p);
                        Axpy(hState[p * MAX_D], bF32[i * MAX_D], xp, MAX_D);
                    }
                    PipeBarrier<PIPE_V>();

                    for (int32_t p = 0; p < P; ++p) {
                        Mul(tmpMat[p * MAX_D], hState[p * MAX_D], cF32[i * MAX_D], MAX_D);
                    }
                    PipeBarrier<PIPE_V>();

                    WholeReduceSum<float>(yF32[i * MAX_D], tmpMat, MAX_D, MAX_D, 1, 1, 8);
                    PipeBarrier<PIPE_V>();
                    Axpy(yF32[i * MAX_D], xF32[i * MAX_D], dVal, MAX_D);
                    PipeBarrier<PIPE_V>();
                }

                Cast(yBf16, yF32, RoundMode::CAST_RINT, tLen * MAX_D);
                PipeBarrier<PIPE_ALL>();

                for (int32_t i = 0; i < tLen; ++i) {
                    int32_t t = t0 + i;
                    int64_t yOff = ((static_cast<int64_t>(b) * S + t) * H + h) * P;
                    DataCopyPad(yGm[yOff], yBf16[i * MAX_D], cpP);
                }
                PipeBarrier<PIPE_ALL>();
            }

            // Write out final_state[b, h, P, N_st]
            int64_t fsBase = (static_cast<int64_t>(b) * H + h) * P * N_st;
            if (N_st == MAX_D) {
                DataCopyExtParams cpFs{1, static_cast<uint32_t>(P * N_st * sizeof(float)), 0, 0, 0};
                DataCopyPad(fsGm[fsBase], hState, cpFs);
            } else {
                DataCopyExtParams cpRow{1, static_cast<uint32_t>(N_st * sizeof(float)), 0, 0, 0};
                for (int32_t p = 0; p < P; ++p) {
                    DataCopyPad(fsGm[fsBase + static_cast<int64_t>(p) * N_st], hState[p * MAX_D], cpRow);
                }
            }
            PipeBarrier<PIPE_ALL>();
        }
    }

private:
    TPipe pipe;
    TBuf<TPosition::VECCALC> hStateBuf, tmpMatBuf;
    TBuf<TPosition::VECCALC> xBf16Buf, bBf16Buf, cBf16Buf, yBf16Buf;
    TBuf<TPosition::VECCALC> xF32Buf, bF32Buf, cF32Buf, yF32Buf;
    TBuf<TPosition::VECCALC> dtVecBuf, dAInBuf, dAVecBuf, xScaledBuf, scalarTmpBuf;
    GlobalTensor<bfloat16_t> xGm, bGm, cGm, yGm;
    GlobalTensor<float> dtGm, aGm, dGm, fsGm;
    int32_t B, S, H, G, P, N_st, hpg;
};

extern "C" __global__ __aicore__ void mamba2_ssd_chunk_scan_kernel(
    GM_ADDR x, GM_ADDR dt, GM_ADDR A, GM_ADDR B_mat, GM_ADDR C_mat, GM_ADDR D_skip,
    GM_ADDR y, GM_ADDR final_state,
    int32_t B, int32_t S, int32_t H, int32_t G, int32_t P, int32_t N_st, int32_t chunk_size) {
    Mamba2SsdOracle op;
    op.Init(x, dt, A, B_mat, C_mat, D_skip, y, final_state, B, S, H, G, P, N_st);
    op.Process();
}

void launch_mamba2_ssd_chunk_scan(
    uint32_t blockDim, void* stream,
    void* x, void* dt, void* A, void* B_mat, void* C_mat, void* D_skip,
    void* y, void* final_state,
    int32_t B, int32_t S, int32_t H, int32_t G, int32_t P, int32_t N_st, int32_t chunk_size) {
    mamba2_ssd_chunk_scan_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(x), reinterpret_cast<uint8_t*>(dt),
        reinterpret_cast<uint8_t*>(A), reinterpret_cast<uint8_t*>(B_mat),
        reinterpret_cast<uint8_t*>(C_mat), reinterpret_cast<uint8_t*>(D_skip),
        reinterpret_cast<uint8_t*>(y), reinterpret_cast<uint8_t*>(final_state),
        B, S, H, G, P, N_st, chunk_size);
}
KERNEL_EOF

cat << 'SOL_EOF' > solution.py
import torch
import torch_npu
import c2a_ext

def mamba2_ssd_chunk_scan(
    x: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B_mat: torch.Tensor,
    C_mat: torch.Tensor,
    D_skip: torch.Tensor,
    chunk_size: int = 64,
) -> tuple[torch.Tensor, torch.Tensor]:
    return c2a_ext.mamba2_ssd_chunk_scan(
        x.contiguous(),
        dt.contiguous(),
        A.contiguous(),
        B_mat.contiguous(),
        C_mat.contiguous(),
        D_skip.contiguous(),
        int(chunk_size),
    )
SOL_EOF

bash build.sh
python3 dev_bench.py
