#!/usr/bin/env bash
set -euo pipefail
cd /workspace

cat << 'KERNEL_EOF' > csrc/kernel.cpp
#include "kernel_operator.h"
#include <cstdint>

using namespace AscendC;

// Clean Ascend C Oracle baseline for O(3)-Equivariant Clebsch-Gordan Tensor Product (l_max=2)
// fused with CSR edge-to-node aggregation.
// Factors edge spherical harmonics sh[e, 0..8] outside the C-channel vector loop so each active
// (path p, input irrep i1) computes ONE length-C vector Mul followed by vector Axpy updates!
constexpr int32_t MAX_C = 128;

class EquivariantCgTpOracle {
public:
    __aicore__ inline EquivariantCgTpOracle() {}

    __aicore__ inline void Init(
        GM_ADDR x, GM_ADDR sh, GM_ADDR w, GM_ADDR src_idx, GM_ADDR row_ptr, GM_ADDR out,
        int64_t N_nodes, int64_t E, int64_t C) {
        xGm.SetGlobalBuffer((__gm__ float*)x, N_nodes * C * 9);
        shGm.SetGlobalBuffer((__gm__ float*)sh, E * 9);
        wGm.SetGlobalBuffer((__gm__ float*)w, E * C * 11);
        srcGm.SetGlobalBuffer((__gm__ int32_t*)src_idx, E);
        rowPtrGm.SetGlobalBuffer((__gm__ int32_t*)row_ptr, N_nodes + 1);
        outGm.SetGlobalBuffer((__gm__ float*)out, N_nodes * C * 9);

        this->N = N_nodes;
        this->E = E;
        this->C = C;

        pipe.InitBuffer(accBuf, 9 * MAX_C * sizeof(float));     // 4.6 KB
        pipe.InitBuffer(xRawBuf, MAX_C * 9 * sizeof(float));    // 4.6 KB
        pipe.InitBuffer(xIrrepBuf, 9 * MAX_C * sizeof(float));  // 4.6 KB
        pipe.InitBuffer(wRawBuf, MAX_C * 11 * sizeof(float));   // 5.6 KB
        pipe.InitBuffer(wPathBuf, 11 * MAX_C * sizeof(float));  // 5.6 KB
        pipe.InitBuffer(wxBuf, MAX_C * sizeof(float));          // 0.5 KB
        pipe.InitBuffer(shBuf, 16 * sizeof(float));             // 64 B
    }

    __aicore__ inline void Process() {
        int64_t coreIdx = GetBlockIdx();
        int64_t coreNum = GetBlockNum();
        int32_t c32 = static_cast<int32_t>(C);

        LocalTensor<float> acc = accBuf.Get<float>();
        LocalTensor<float> xRaw = xRawBuf.Get<float>();
        LocalTensor<float> xIrrep = xIrrepBuf.Get<float>();
        LocalTensor<float> wRaw = wRawBuf.Get<float>();
        LocalTensor<float> wPath = wPathBuf.Get<float>();
        LocalTensor<float> wx = wxBuf.Get<float>();
        LocalTensor<float> shU = shBuf.Get<float>();
        float shLoc[9];

        for (int64_t dst = coreIdx; dst < N; dst += coreNum) {
            Duplicate(acc, 0.0f, 9 * c32);
            PipeBarrier<PIPE_ALL>();

            int32_t eStart = rowPtrGm.GetValue(dst);
            int32_t eEnd = rowPtrGm.GetValue(dst + 1);

            for (int32_t e = eStart; e < eEnd; ++e) {
                int32_t src = srcGm.GetValue(e);

                DataCopy(xRaw, xGm[static_cast<int64_t>(src) * C * 9], c32 * 9);
                DataCopy(wRaw, wGm[static_cast<int64_t>(e) * C * 11], c32 * 11);
                DataCopyExtParams shCp{1, 9 * sizeof(float), 0, 0, 0};
                DataCopyPadExtParams<float> shPad{false, 0, 0, 0};
                DataCopyPad(shU, shGm[static_cast<int64_t>(e) * 9], shCp, shPad);
                PipeBarrier<PIPE_ALL>();

                for (int32_t k = 0; k < 9; ++k) shLoc[k] = shU.GetValue(k);

                // Deinterleave x[C, 9] -> xIrrep[9, C] and w[C, 11] -> wPath[11, C]
                for (int32_t c = 0; c < c32; ++c) {
                    int32_t xb = c * 9;
                    for (int32_t k = 0; k < 9; ++k) xIrrep.SetValue(k * c32 + c, xRaw.GetValue(xb + k));
                    int32_t wb = c * 11;
                    for (int32_t p = 0; p < 11; ++p) wPath.SetValue(p * c32 + c, wRaw.GetValue(wb + p));
                }
                PipeBarrier<PIPE_ALL>();

                // Unrolled exact 83-entry Clebsch-Gordan contraction vectorized across C channels
                Mul(wx, wPath[0 * c32], xIrrep[0 * c32], c32);
                PipeBarrier<PIPE_V>();
                { float cVal = (1.000000000f * shLoc[0]); Axpy(acc[0 * c32], wx, cVal, c32); }
                PipeBarrier<PIPE_V>();
                Mul(wx, wPath[1 * c32], xIrrep[0 * c32], c32);
                PipeBarrier<PIPE_V>();
                { float cVal = (1.000000000f * shLoc[1]); Axpy(acc[1 * c32], wx, cVal, c32); }
                { float cVal = (1.000000000f * shLoc[2]); Axpy(acc[2 * c32], wx, cVal, c32); }
                { float cVal = (1.000000000f * shLoc[3]); Axpy(acc[3 * c32], wx, cVal, c32); }
                PipeBarrier<PIPE_V>();
                Mul(wx, wPath[2 * c32], xIrrep[0 * c32], c32);
                PipeBarrier<PIPE_V>();
                { float cVal = (1.000000000f * shLoc[4]); Axpy(acc[4 * c32], wx, cVal, c32); }
                { float cVal = (1.000000000f * shLoc[5]); Axpy(acc[5 * c32], wx, cVal, c32); }
                { float cVal = (1.000000000f * shLoc[6]); Axpy(acc[6 * c32], wx, cVal, c32); }
                { float cVal = (1.000000000f * shLoc[7]); Axpy(acc[7 * c32], wx, cVal, c32); }
                { float cVal = (1.000000000f * shLoc[8]); Axpy(acc[8 * c32], wx, cVal, c32); }
                PipeBarrier<PIPE_V>();
                Mul(wx, wPath[3 * c32], xIrrep[1 * c32], c32);
                PipeBarrier<PIPE_V>();
                { float cVal = (1.000000000f * shLoc[0]); Axpy(acc[1 * c32], wx, cVal, c32); }
                PipeBarrier<PIPE_V>();
                Mul(wx, wPath[3 * c32], xIrrep[2 * c32], c32);
                PipeBarrier<PIPE_V>();
                { float cVal = (1.000000000f * shLoc[0]); Axpy(acc[2 * c32], wx, cVal, c32); }
                PipeBarrier<PIPE_V>();
                Mul(wx, wPath[3 * c32], xIrrep[3 * c32], c32);
                PipeBarrier<PIPE_V>();
                { float cVal = (1.000000000f * shLoc[0]); Axpy(acc[3 * c32], wx, cVal, c32); }
                PipeBarrier<PIPE_V>();
                Mul(wx, wPath[4 * c32], xIrrep[1 * c32], c32);
                PipeBarrier<PIPE_V>();
                { float cVal = (-0.577350269f * shLoc[1]); Axpy(acc[0 * c32], wx, cVal, c32); }
                PipeBarrier<PIPE_V>();
                Mul(wx, wPath[4 * c32], xIrrep[2 * c32], c32);
                PipeBarrier<PIPE_V>();
                { float cVal = (-0.577350269f * shLoc[2]); Axpy(acc[0 * c32], wx, cVal, c32); }
                PipeBarrier<PIPE_V>();
                Mul(wx, wPath[4 * c32], xIrrep[3 * c32], c32);
                PipeBarrier<PIPE_V>();
                { float cVal = (-0.577350269f * shLoc[3]); Axpy(acc[0 * c32], wx, cVal, c32); }
                PipeBarrier<PIPE_V>();
                Mul(wx, wPath[5 * c32], xIrrep[1 * c32], c32);
                PipeBarrier<PIPE_V>();
                { float cVal = (0.707106781f * shLoc[3]); Axpy(acc[4 * c32], wx, cVal, c32); }
                { float cVal = (0.707106781f * shLoc[2]); Axpy(acc[5 * c32], wx, cVal, c32); }
                { float cVal = (-0.408248290f * shLoc[1]); Axpy(acc[6 * c32], wx, cVal, c32); }
                { float cVal = (-0.707106781f * shLoc[1]); Axpy(acc[8 * c32], wx, cVal, c32); }
                PipeBarrier<PIPE_V>();
                Mul(wx, wPath[5 * c32], xIrrep[2 * c32], c32);
                PipeBarrier<PIPE_V>();
                { float cVal = (0.707106781f * shLoc[1]); Axpy(acc[5 * c32], wx, cVal, c32); }
                { float cVal = (0.816496581f * shLoc[2]); Axpy(acc[6 * c32], wx, cVal, c32); }
                { float cVal = (0.707106781f * shLoc[3]); Axpy(acc[7 * c32], wx, cVal, c32); }
                PipeBarrier<PIPE_V>();
                Mul(wx, wPath[5 * c32], xIrrep[3 * c32], c32);
                PipeBarrier<PIPE_V>();
                { float cVal = (0.707106781f * shLoc[1]); Axpy(acc[4 * c32], wx, cVal, c32); }
                { float cVal = (-0.408248290f * shLoc[3]); Axpy(acc[6 * c32], wx, cVal, c32); }
                { float cVal = (0.707106781f * shLoc[2]); Axpy(acc[7 * c32], wx, cVal, c32); }
                { float cVal = (0.707106781f * shLoc[3]); Axpy(acc[8 * c32], wx, cVal, c32); }
                PipeBarrier<PIPE_V>();
                Mul(wx, wPath[6 * c32], xIrrep[1 * c32], c32);
                PipeBarrier<PIPE_V>();
                { float cVal = (0.316227766f * shLoc[6]) + (0.547722558f * shLoc[8]); Axpy(acc[1 * c32], wx, cVal, c32); }
                { float cVal = (-0.547722558f * shLoc[5]); Axpy(acc[2 * c32], wx, cVal, c32); }
                { float cVal = (-0.547722558f * shLoc[4]); Axpy(acc[3 * c32], wx, cVal, c32); }
                PipeBarrier<PIPE_V>();
                Mul(wx, wPath[6 * c32], xIrrep[2 * c32], c32);
                PipeBarrier<PIPE_V>();
                { float cVal = (-0.547722558f * shLoc[5]); Axpy(acc[1 * c32], wx, cVal, c32); }
                { float cVal = (-0.632455532f * shLoc[6]); Axpy(acc[2 * c32], wx, cVal, c32); }
                { float cVal = (-0.547722558f * shLoc[7]); Axpy(acc[3 * c32], wx, cVal, c32); }
                PipeBarrier<PIPE_V>();
                Mul(wx, wPath[6 * c32], xIrrep[3 * c32], c32);
                PipeBarrier<PIPE_V>();
                { float cVal = (-0.547722558f * shLoc[4]); Axpy(acc[1 * c32], wx, cVal, c32); }
                { float cVal = (-0.547722558f * shLoc[7]); Axpy(acc[2 * c32], wx, cVal, c32); }
                { float cVal = (0.316227766f * shLoc[6]) + (-0.547722558f * shLoc[8]); Axpy(acc[3 * c32], wx, cVal, c32); }
                PipeBarrier<PIPE_V>();
                Mul(wx, wPath[7 * c32], xIrrep[4 * c32], c32);
                PipeBarrier<PIPE_V>();
                { float cVal = (1.000000000f * shLoc[0]); Axpy(acc[4 * c32], wx, cVal, c32); }
                PipeBarrier<PIPE_V>();
                Mul(wx, wPath[7 * c32], xIrrep[5 * c32], c32);
                PipeBarrier<PIPE_V>();
                { float cVal = (1.000000000f * shLoc[0]); Axpy(acc[5 * c32], wx, cVal, c32); }
                PipeBarrier<PIPE_V>();
                Mul(wx, wPath[7 * c32], xIrrep[6 * c32], c32);
                PipeBarrier<PIPE_V>();
                { float cVal = (1.000000000f * shLoc[0]); Axpy(acc[6 * c32], wx, cVal, c32); }
                PipeBarrier<PIPE_V>();
                Mul(wx, wPath[7 * c32], xIrrep[7 * c32], c32);
                PipeBarrier<PIPE_V>();
                { float cVal = (1.000000000f * shLoc[0]); Axpy(acc[7 * c32], wx, cVal, c32); }
                PipeBarrier<PIPE_V>();
                Mul(wx, wPath[7 * c32], xIrrep[8 * c32], c32);
                PipeBarrier<PIPE_V>();
                { float cVal = (1.000000000f * shLoc[0]); Axpy(acc[8 * c32], wx, cVal, c32); }
                PipeBarrier<PIPE_V>();
                Mul(wx, wPath[8 * c32], xIrrep[4 * c32], c32);
                PipeBarrier<PIPE_V>();
                { float cVal = (-0.547722558f * shLoc[3]); Axpy(acc[1 * c32], wx, cVal, c32); }
                { float cVal = (-0.547722558f * shLoc[1]); Axpy(acc[3 * c32], wx, cVal, c32); }
                PipeBarrier<PIPE_V>();
                Mul(wx, wPath[8 * c32], xIrrep[5 * c32], c32);
                PipeBarrier<PIPE_V>();
                { float cVal = (-0.547722558f * shLoc[2]); Axpy(acc[1 * c32], wx, cVal, c32); }
                { float cVal = (-0.547722558f * shLoc[1]); Axpy(acc[2 * c32], wx, cVal, c32); }
                PipeBarrier<PIPE_V>();
                Mul(wx, wPath[8 * c32], xIrrep[6 * c32], c32);
                PipeBarrier<PIPE_V>();
                { float cVal = (0.316227766f * shLoc[1]); Axpy(acc[1 * c32], wx, cVal, c32); }
                { float cVal = (-0.632455532f * shLoc[2]); Axpy(acc[2 * c32], wx, cVal, c32); }
                { float cVal = (0.316227766f * shLoc[3]); Axpy(acc[3 * c32], wx, cVal, c32); }
                PipeBarrier<PIPE_V>();
                Mul(wx, wPath[8 * c32], xIrrep[7 * c32], c32);
                PipeBarrier<PIPE_V>();
                { float cVal = (-0.547722558f * shLoc[3]); Axpy(acc[2 * c32], wx, cVal, c32); }
                { float cVal = (-0.547722558f * shLoc[2]); Axpy(acc[3 * c32], wx, cVal, c32); }
                PipeBarrier<PIPE_V>();
                Mul(wx, wPath[8 * c32], xIrrep[8 * c32], c32);
                PipeBarrier<PIPE_V>();
                { float cVal = (0.547722558f * shLoc[1]); Axpy(acc[1 * c32], wx, cVal, c32); }
                { float cVal = (-0.547722558f * shLoc[3]); Axpy(acc[3 * c32], wx, cVal, c32); }
                PipeBarrier<PIPE_V>();
                Mul(wx, wPath[9 * c32], xIrrep[4 * c32], c32);
                PipeBarrier<PIPE_V>();
                { float cVal = (0.447213595f * shLoc[4]); Axpy(acc[0 * c32], wx, cVal, c32); }
                PipeBarrier<PIPE_V>();
                Mul(wx, wPath[9 * c32], xIrrep[5 * c32], c32);
                PipeBarrier<PIPE_V>();
                { float cVal = (0.447213595f * shLoc[5]); Axpy(acc[0 * c32], wx, cVal, c32); }
                PipeBarrier<PIPE_V>();
                Mul(wx, wPath[9 * c32], xIrrep[6 * c32], c32);
                PipeBarrier<PIPE_V>();
                { float cVal = (0.447213595f * shLoc[6]); Axpy(acc[0 * c32], wx, cVal, c32); }
                PipeBarrier<PIPE_V>();
                Mul(wx, wPath[9 * c32], xIrrep[7 * c32], c32);
                PipeBarrier<PIPE_V>();
                { float cVal = (0.447213595f * shLoc[7]); Axpy(acc[0 * c32], wx, cVal, c32); }
                PipeBarrier<PIPE_V>();
                Mul(wx, wPath[9 * c32], xIrrep[8 * c32], c32);
                PipeBarrier<PIPE_V>();
                { float cVal = (0.447213595f * shLoc[8]); Axpy(acc[0 * c32], wx, cVal, c32); }
                PipeBarrier<PIPE_V>();
                Mul(wx, wPath[10 * c32], xIrrep[4 * c32], c32);
                PipeBarrier<PIPE_V>();
                { float cVal = (0.534522484f * shLoc[6]); Axpy(acc[4 * c32], wx, cVal, c32); }
                { float cVal = (-0.462910050f * shLoc[7]); Axpy(acc[5 * c32], wx, cVal, c32); }
                { float cVal = (0.534522484f * shLoc[4]); Axpy(acc[6 * c32], wx, cVal, c32); }
                { float cVal = (-0.462910050f * shLoc[5]); Axpy(acc[7 * c32], wx, cVal, c32); }
                PipeBarrier<PIPE_V>();
                Mul(wx, wPath[10 * c32], xIrrep[5 * c32], c32);
                PipeBarrier<PIPE_V>();
                { float cVal = (-0.462910050f * shLoc[7]); Axpy(acc[4 * c32], wx, cVal, c32); }
                { float cVal = (-0.267261242f * shLoc[6]) + (0.462910050f * shLoc[8]); Axpy(acc[5 * c32], wx, cVal, c32); }
                { float cVal = (-0.267261242f * shLoc[5]); Axpy(acc[6 * c32], wx, cVal, c32); }
                { float cVal = (-0.462910050f * shLoc[4]); Axpy(acc[7 * c32], wx, cVal, c32); }
                { float cVal = (0.462910050f * shLoc[5]); Axpy(acc[8 * c32], wx, cVal, c32); }
                PipeBarrier<PIPE_V>();
                Mul(wx, wPath[10 * c32], xIrrep[6 * c32], c32);
                PipeBarrier<PIPE_V>();
                { float cVal = (0.534522484f * shLoc[4]); Axpy(acc[4 * c32], wx, cVal, c32); }
                { float cVal = (-0.267261242f * shLoc[5]); Axpy(acc[5 * c32], wx, cVal, c32); }
                { float cVal = (-0.534522484f * shLoc[6]); Axpy(acc[6 * c32], wx, cVal, c32); }
                { float cVal = (-0.267261242f * shLoc[7]); Axpy(acc[7 * c32], wx, cVal, c32); }
                { float cVal = (0.534522484f * shLoc[8]); Axpy(acc[8 * c32], wx, cVal, c32); }
                PipeBarrier<PIPE_V>();
                Mul(wx, wPath[10 * c32], xIrrep[7 * c32], c32);
                PipeBarrier<PIPE_V>();
                { float cVal = (-0.462910050f * shLoc[5]); Axpy(acc[4 * c32], wx, cVal, c32); }
                { float cVal = (-0.462910050f * shLoc[4]); Axpy(acc[5 * c32], wx, cVal, c32); }
                { float cVal = (-0.267261242f * shLoc[7]); Axpy(acc[6 * c32], wx, cVal, c32); }
                { float cVal = (-0.267261242f * shLoc[6]) + (-0.462910050f * shLoc[8]); Axpy(acc[7 * c32], wx, cVal, c32); }
                { float cVal = (-0.462910050f * shLoc[7]); Axpy(acc[8 * c32], wx, cVal, c32); }
                PipeBarrier<PIPE_V>();
                Mul(wx, wPath[10 * c32], xIrrep[8 * c32], c32);
                PipeBarrier<PIPE_V>();
                { float cVal = (0.462910050f * shLoc[5]); Axpy(acc[5 * c32], wx, cVal, c32); }
                { float cVal = (0.534522484f * shLoc[8]); Axpy(acc[6 * c32], wx, cVal, c32); }
                { float cVal = (-0.462910050f * shLoc[7]); Axpy(acc[7 * c32], wx, cVal, c32); }
                { float cVal = (0.534522484f * shLoc[6]); Axpy(acc[8 * c32], wx, cVal, c32); }
                PipeBarrier<PIPE_V>();
                PipeBarrier<PIPE_ALL>();
            }

            // Interleave acc[9, C] -> xRaw[C, 9] and store to out[dst]
            for (int32_t c = 0; c < c32; ++c) {
                int32_t ob = c * 9;
                for (int32_t k = 0; k < 9; ++k) xRaw.SetValue(ob + k, acc.GetValue(k * c32 + c));
            }
            PipeBarrier<PIPE_ALL>();
            DataCopy(outGm[dst * C * 9], xRaw, c32 * 9);
            PipeBarrier<PIPE_ALL>();
        }
    }

private:
    TPipe pipe;
    TBuf<TPosition::VECCALC> accBuf, xRawBuf, xIrrepBuf, wRawBuf, wPathBuf, wxBuf, shBuf;
    GlobalTensor<float> xGm, shGm, wGm, outGm;
    GlobalTensor<int32_t> srcGm, rowPtrGm;
    int64_t N, E, C;
};

extern "C" __global__ __aicore__ void equivariant_cg_tp_kernel(
    GM_ADDR x, GM_ADDR sh, GM_ADDR w, GM_ADDR src_idx, GM_ADDR row_ptr, GM_ADDR out,
    int64_t N_nodes, int64_t E, int64_t C) {
    EquivariantCgTpOracle op;
    op.Init(x, sh, w, src_idx, row_ptr, out, N_nodes, E, C);
    op.Process();
}

void launch_equivariant_cg_tp(
    uint32_t blockDim, void* stream,
    void* x, void* sh, void* w, void* src_idx, void* row_ptr, void* out,
    int64_t N_nodes, int64_t E, int64_t C) {
    equivariant_cg_tp_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(x), reinterpret_cast<uint8_t*>(sh),
        reinterpret_cast<uint8_t*>(w), reinterpret_cast<uint8_t*>(src_idx),
        reinterpret_cast<uint8_t*>(row_ptr), reinterpret_cast<uint8_t*>(out),
        N_nodes, E, C);
}

KERNEL_EOF

cat << 'SOL_EOF' > solution.py
import torch
import torch_npu
import c2a_ext

def equivariant_cg_tp(
    x: torch.Tensor,
    sh: torch.Tensor,
    w: torch.Tensor,
    src_idx: torch.Tensor,
    row_ptr: torch.Tensor,
) -> torch.Tensor:
    return c2a_ext.equivariant_cg_tp(x, sh, w, src_idx, row_ptr)
SOL_EOF

bash build.sh
python3 dev_bench.py
