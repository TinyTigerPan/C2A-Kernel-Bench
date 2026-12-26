#!/usr/bin/env bash
set -euo pipefail
cd /workspace

cat << 'KERNEL_EOF' > csrc/kernel.cpp
#include "kernel_operator.h"
#include <cstdint>

using namespace AscendC;

// Load-Balanced CSR SpMM on Ascend 910B3:
// Uses on-device binary search over row_ptr to partition rows by cumulative NNZ
// across all 40 AI Cores (zero atomics, balanced even under extreme power-law hub skew).
// Batches 8 B_mat row loads consecutively via DataCopyPad before vector FMA accumulation!
constexpr int32_t MAX_N = 128;
constexpr int32_t ROW_CHUNK = 128;
constexpr int32_t EDGE_TILE = 64;
constexpr int32_t BATCH_B = 8;

class CsrSpmmBalancedOracle {
public:
    __aicore__ inline CsrSpmmBalancedOracle() {}

    __aicore__ inline void Init(
        GM_ADDR row_ptr, GM_ADDR col_idx, GM_ADDR values, GM_ADDR B_mat, GM_ADDR C_out,
        int32_t M, int32_t K, int32_t N, int32_t NNZ) {
        rowPtrGm.SetGlobalBuffer((__gm__ int32_t*)row_ptr, M + 1);
        colIdxGm.SetGlobalBuffer((__gm__ int32_t*)col_idx, NNZ > 0 ? NNZ : 1);
        valGm.SetGlobalBuffer((__gm__ float*)values, NNZ > 0 ? NNZ : 1);
        bMatGm.SetGlobalBuffer((__gm__ float*)B_mat, static_cast<int64_t>(K) * N);
        cOutGm.SetGlobalBuffer((__gm__ float*)C_out, static_cast<int64_t>(M) * N);

        this->M = M; this->K = K; this->N = N; this->NNZ = NNZ;
        this->nAligned = ((N + 7) / 8) * 8;

        pipe.InitBuffer(scalarIntBuf, 32);                                    // 32 B
        pipe.InitBuffer(rpBuf, (ROW_CHUNK + 8) * sizeof(int32_t));            // 544 B
        pipe.InitBuffer(colBuf, EDGE_TILE * sizeof(int32_t));                 // 256 B
        pipe.InitBuffer(valBuf, EDGE_TILE * sizeof(float));                   // 256 B
        pipe.InitBuffer(bBatchBuf, BATCH_B * MAX_N * sizeof(float));          // 4 KB
        pipe.InitBuffer(accBuf, MAX_N * sizeof(float));                       // 512 B
        pipe.InitBuffer(tmpBuf, MAX_N * sizeof(float));                       // 512 B
    }

    __aicore__ inline int32_t ReadRowPtrAt(int32_t idx, LocalTensor<int32_t>& sBuf) {
        DataCopyExtParams cp{1, static_cast<uint32_t>(sizeof(int32_t)), 0, 0, 0};
        DataCopyPadExtParams<int32_t> pad{false, 0, 0, 0};
        DataCopyPad(sBuf, rowPtrGm[idx], cp, pad);
        PipeBarrier<PIPE_ALL>();
        return sBuf.GetValue(0);
    }

    __aicore__ inline int32_t FindSplitRow(int64_t targetNnz, LocalTensor<int32_t>& sBuf) {
        int32_t lo = 0, hi = M;
        while (lo < hi) {
            int32_t mid = (lo + hi) >> 1;
            int32_t v = ReadRowPtrAt(mid, sBuf);
            if (static_cast<int64_t>(v) < targetNnz) lo = mid + 1;
            else hi = mid;
        }
        return lo;
    }

    __aicore__ inline void Process() {
        int32_t coreIdx = GetBlockIdx();
        int32_t coreNum = GetBlockNum();

        LocalTensor<int32_t> sBuf   = scalarIntBuf.Get<int32_t>();
        LocalTensor<int32_t> rpLoc  = rpBuf.Get<int32_t>();
        LocalTensor<int32_t> colLoc = colBuf.Get<int32_t>();
        LocalTensor<float>   valLoc = valBuf.Get<float>();
        LocalTensor<float>   bBatch = bBatchBuf.Get<float>();
        LocalTensor<float>   acc    = accBuf.Get<float>();
        LocalTensor<float>   tmp    = tmpBuf.Get<float>();

        int32_t rowStart = 0;
        int32_t rowEnd = M;
        if (NNZ > 0 && coreNum > 1) {
            if (coreIdx > 0) {
                int64_t t0 = (static_cast<int64_t>(coreIdx) * NNZ) / coreNum;
                rowStart = FindSplitRow(t0, sBuf);
            }
            if (coreIdx + 1 < coreNum) {
                int64_t t1 = (static_cast<int64_t>(coreIdx + 1) * NNZ) / coreNum;
                rowEnd = FindSplitRow(t1, sBuf);
            }
        } else if (NNZ == 0) {
            rowStart = (coreIdx * M) / coreNum;
            rowEnd = ((coreIdx + 1) * M) / coreNum;
        }

        DataCopyExtParams bCp{1, static_cast<uint32_t>(N * sizeof(float)), 0, 0, 0};
        DataCopyPadExtParams<float> fPad{false, 0, 0, 0.0f};
        DataCopyPadExtParams<int32_t> iPad{false, 0, 0, 0};

        for (int32_t r0 = rowStart; r0 < rowEnd; r0 += ROW_CHUNK) {
            int32_t rCnt = (r0 + ROW_CHUNK <= rowEnd) ? ROW_CHUNK : (rowEnd - r0);
            DataCopyExtParams rpCp{1, static_cast<uint32_t>((rCnt + 1) * sizeof(int32_t)), 0, 0, 0};
            DataCopyPad(rpLoc, rowPtrGm[r0], rpCp, iPad);
            PipeBarrier<PIPE_ALL>();

            for (int32_t ri = 0; ri < rCnt; ++ri) {
                int32_t r = r0 + ri;
                int32_t e0 = rpLoc.GetValue(ri);
                int32_t e1 = rpLoc.GetValue(ri + 1);

                Duplicate(acc, 0.0f, nAligned);
                PipeBarrier<PIPE_V>();

                for (int32_t e = e0; e < e1; e += EDGE_TILE) {
                    int32_t eCnt = (e + EDGE_TILE <= e1) ? EDGE_TILE : (e1 - e);
                    DataCopyExtParams eCp{1, static_cast<uint32_t>(eCnt * sizeof(int32_t)), 0, 0, 0};
                    DataCopyPad(colLoc, colIdxGm[e], eCp, iPad);
                    DataCopyPad(valLoc, valGm[e], eCp, fPad);
                    PipeBarrier<PIPE_ALL>();

                    for (int32_t t0 = 0; t0 < eCnt; t0 += BATCH_B) {
                        int32_t bCnt = (t0 + BATCH_B <= eCnt) ? BATCH_B : (eCnt - t0);
                        // Pipeline up to BATCH_B MTE2 loads back-to-back
                        for (int32_t k = 0; k < bCnt; ++k) {
                            int32_t col = colLoc.GetValue(t0 + k);
                            int64_t bOff = static_cast<int64_t>(col) * N;
                            DataCopyPad(bBatch[k * MAX_N], bMatGm[bOff], bCp, fPad);
                        }
                        PipeBarrier<PIPE_ALL>();
                        for (int32_t k = 0; k < bCnt; ++k) {
                            float v = valLoc.GetValue(t0 + k);
                            Muls(tmp, bBatch[k * MAX_N], v, nAligned);
                            PipeBarrier<PIPE_V>();
                            Add(acc, acc, tmp, nAligned);
                            PipeBarrier<PIPE_V>();
                        }
                        PipeBarrier<PIPE_ALL>();
                    }
                }

                PipeBarrier<PIPE_ALL>();
                int64_t cOff = static_cast<int64_t>(r) * N;
                DataCopyPad(cOutGm[cOff], acc, bCp);
                PipeBarrier<PIPE_ALL>();
            }
        }
    }

private:
    TPipe pipe;
    TBuf<TPosition::VECCALC> scalarIntBuf, rpBuf, colBuf, valBuf, bBatchBuf, accBuf, tmpBuf;
    GlobalTensor<int32_t> rowPtrGm, colIdxGm;
    GlobalTensor<float> valGm, bMatGm, cOutGm;
    int32_t M, K, N, NNZ, nAligned;
};

extern "C" __global__ __aicore__ void csr_spmm_balanced_kernel(
    GM_ADDR row_ptr, GM_ADDR col_idx, GM_ADDR values, GM_ADDR B_mat, GM_ADDR C_out,
    int32_t M, int32_t K, int32_t N, int32_t NNZ) {
    CsrSpmmBalancedOracle op;
    op.Init(row_ptr, col_idx, values, B_mat, C_out, M, K, N, NNZ);
    op.Process();
}

void launch_csr_spmm_balanced(
    uint32_t blockDim, void* stream,
    void* row_ptr, void* col_idx, void* values, void* B_mat, void* C_out,
    int32_t M, int32_t K, int32_t N, int32_t NNZ) {
    csr_spmm_balanced_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(row_ptr), reinterpret_cast<uint8_t*>(col_idx),
        reinterpret_cast<uint8_t*>(values), reinterpret_cast<uint8_t*>(B_mat),
        reinterpret_cast<uint8_t*>(C_out), M, K, N, NNZ);
}

KERNEL_EOF

cat << 'SOL_EOF' > solution.py
import torch
import torch_npu
import c2a_ext

def csr_spmm_balanced(
    row_ptr: torch.Tensor,
    col_idx: torch.Tensor,
    values: torch.Tensor,
    B_mat: torch.Tensor,
) -> torch.Tensor:
    return c2a_ext.csr_spmm_balanced(row_ptr, col_idx, values, B_mat)
SOL_EOF

bash build.sh
python3 dev_bench.py
