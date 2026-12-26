#!/usr/bin/env bash
set -euo pipefail
cd /workspace

cat << 'KERNEL_EOF' > csrc/kernel.cpp
#include "kernel_operator.h"
#include <cstdint>

using namespace AscendC;

constexpr int32_t MAX_C = 128;
constexpr int32_t MAX_S = 8;
constexpr int32_t MAX_K3 = 8;
constexpr int32_t MAX_K2 = 8;
constexpr int32_t MAX_P3 = 128;
constexpr int32_t MAX_P2 = 64;
constexpr int32_t SP_BATCH = 64;

class MaceSymContractOracle {
public:
    __aicore__ inline MaceSymContractOracle() {}

    __aicore__ inline void Init(
        GM_ADDR node_feats, GM_ADDR node_species,
        GM_ADDR w3, GM_ADDR w2, GM_ADDR w1,
        GM_ADDR cg3_idx, GM_ADDR cg3_path, GM_ADDR cg3_val,
        GM_ADDR cg2_idx, GM_ADDR cg2_path, GM_ADDR cg2_val,
        GM_ADDR out,
        int64_t N, int64_t C, int64_t S, int64_t K3, int64_t K2, int64_t P3, int64_t P2) {
        this->N = N; this->C = C; this->S = S;
        this->K3 = K3; this->K2 = K2; this->P3 = P3; this->P2 = P2;
        this->c32 = static_cast<int32_t>(C);
        this->cAlign = ((this->c32 + 7) / 8) * 8;

        xGm.SetGlobalBuffer((__gm__ float*)node_feats, N * C * 9);
        spGm.SetGlobalBuffer((__gm__ int32_t*)node_species, N);
        w3Gm.SetGlobalBuffer((__gm__ float*)w3, S * K3 * C);
        w2Gm.SetGlobalBuffer((__gm__ float*)w2, S * K2 * C);
        w1Gm.SetGlobalBuffer((__gm__ float*)w1, S * C);
        cg3IdxGm.SetGlobalBuffer((__gm__ int32_t*)cg3_idx, P3 * 3);
        cg3PathGm.SetGlobalBuffer((__gm__ int32_t*)cg3_path, P3);
        cg3ValGm.SetGlobalBuffer((__gm__ float*)cg3_val, P3);
        cg2IdxGm.SetGlobalBuffer((__gm__ int32_t*)cg2_idx, P2 * 2);
        cg2PathGm.SetGlobalBuffer((__gm__ int32_t*)cg2_path, P2);
        cg2ValGm.SetGlobalBuffer((__gm__ float*)cg2_val, P2);
        outGm.SetGlobalBuffer((__gm__ float*)out, N * C);

        // Allocate UB buffers (~48 KB total for S=4, K3=5, K2=3, C=128)
        pipe.InitBuffer(w1Buf, MAX_S * MAX_C * sizeof(float));          // 4 KB
        pipe.InitBuffer(w2Buf, MAX_S * MAX_K2 * MAX_C * sizeof(float)); // 32 KB
        pipe.InitBuffer(w3Buf, MAX_S * MAX_K3 * MAX_C * sizeof(float)); // 32 KB
        pipe.InitBuffer(xRawBuf, MAX_C * 9 * sizeof(float));            // 4.6 KB
        pipe.InitBuffer(aIrrepBuf, 9 * MAX_C * sizeof(float));          // 4.6 KB
        pipe.InitBuffer(prodBuf, MAX_C * sizeof(float));                // 0.5 KB
        pipe.InitBuffer(prod2Buf, MAX_C * sizeof(float));               // 0.5 KB
        pipe.InitBuffer(pathAccBuf, MAX_C * sizeof(float));             // 0.5 KB
        pipe.InitBuffer(outBuf, MAX_C * sizeof(float));                 // 0.5 KB
        pipe.InitBuffer(gatherOffBuf, MAX_C * sizeof(uint32_t));        // 0.5 KB
        pipe.InitBuffer(spBuf, SP_BATCH * sizeof(int32_t));             // 0.25 KB
        pipe.InitBuffer(cgTmpIntBuf, MAX_P3 * 3 * sizeof(int32_t));     // 1.5 KB
        pipe.InitBuffer(cgTmpFltBuf, MAX_P3 * sizeof(float));           // 0.5 KB
    }

    __aicore__ inline void Process() {
        int64_t coreIdx = GetBlockIdx();
        int64_t coreNum = GetBlockNum();

        // Contiguous block partition across cores for optimal GM locality
        int64_t perCore = (N + coreNum - 1) / coreNum;
        int64_t nStart = coreIdx * perCore;
        int64_t nEnd = nStart + perCore;
        if (nEnd > N) nEnd = N;
        if (nStart >= nEnd) return;

        // 1. Load CG tables into fast register/stack arrays via DataCopyPad (zero GM GetValue)
        int32_t c3m1[MAX_P3], c3m2[MAX_P3], c3m3[MAX_P3], c3k[MAX_P3];
        float c3v[MAX_P3];
        int32_t c2m1[MAX_P2], c2m2[MAX_P2], c2k[MAX_P2];
        float c2v[MAX_P2];

        LocalTensor<int32_t> cgInt = cgTmpIntBuf.Get<int32_t>();
        LocalTensor<float> cgFlt = cgTmpFltBuf.Get<float>();
        DataCopyPadExtParams<int32_t> padI{false, 0, 0, 0};
        DataCopyPadExtParams<float> padF{false, 0, 0, 0};

        if (P3 > 0) {
            DataCopyPad(cgInt, cg3IdxGm, {1, static_cast<uint32_t>(P3 * 3 * sizeof(int32_t)), 0, 0, 0}, padI);
            DataCopyPad(cgFlt, cg3ValGm, {1, static_cast<uint32_t>(P3 * sizeof(float)), 0, 0, 0}, padF);
            PipeBarrier<PIPE_ALL>();
            for (int32_t p = 0; p < P3; ++p) {
                c3m1[p] = cgInt.GetValue(p * 3 + 0);
                c3m2[p] = cgInt.GetValue(p * 3 + 1);
                c3m3[p] = cgInt.GetValue(p * 3 + 2);
                c3v[p]  = cgFlt.GetValue(p);
            }
            PipeBarrier<PIPE_ALL>();
            DataCopyPad(cgInt, cg3PathGm, {1, static_cast<uint32_t>(P3 * sizeof(int32_t)), 0, 0, 0}, padI);
            PipeBarrier<PIPE_ALL>();
            for (int32_t p = 0; p < P3; ++p) c3k[p] = cgInt.GetValue(p);
        }
        if (P2 > 0) {
            PipeBarrier<PIPE_ALL>();
            DataCopyPad(cgInt, cg2IdxGm, {1, static_cast<uint32_t>(P2 * 2 * sizeof(int32_t)), 0, 0, 0}, padI);
            DataCopyPad(cgFlt, cg2ValGm, {1, static_cast<uint32_t>(P2 * sizeof(float)), 0, 0, 0}, padF);
            PipeBarrier<PIPE_ALL>();
            for (int32_t p = 0; p < P2; ++p) {
                c2m1[p] = cgInt.GetValue(p * 2 + 0);
                c2m2[p] = cgInt.GetValue(p * 2 + 1);
                c2v[p]  = cgFlt.GetValue(p);
            }
            PipeBarrier<PIPE_ALL>();
            DataCopyPad(cgInt, cg2PathGm, {1, static_cast<uint32_t>(P2 * sizeof(int32_t)), 0, 0, 0}, padI);
            PipeBarrier<PIPE_ALL>();
            for (int32_t p = 0; p < P2; ++p) c2k[p] = cgInt.GetValue(p);
        }

        // 2. Preload all species weights w1, w2, w3 into UB ONCE!
        LocalTensor<float> w1U = w1Buf.Get<float>();
        LocalTensor<float> w2U = w2Buf.Get<float>();
        LocalTensor<float> w3U = w3Buf.Get<float>();
        for (int32_t s = 0; s < S; ++s) {
            DataCopyPad(w1U[s * cAlign], w1Gm[static_cast<int64_t>(s) * C],
                        {1, static_cast<uint32_t>(c32 * sizeof(float)), 0, 0, 0}, padF);
            for (int32_t k = 0; k < K2; ++k) {
                DataCopyPad(w2U[(s * K2 + k) * cAlign], w2Gm[(static_cast<int64_t>(s) * K2 + k) * C],
                            {1, static_cast<uint32_t>(c32 * sizeof(float)), 0, 0, 0}, padF);
            }
            for (int32_t k = 0; k < K3; ++k) {
                DataCopyPad(w3U[(s * K3 + k) * cAlign], w3Gm[(static_cast<int64_t>(s) * K3 + k) * C],
                            {1, static_cast<uint32_t>(c32 * sizeof(float)), 0, 0, 0}, padF);
            }
        }

        // 3. Build vector Gather byte-offset table for [C, 9] -> [9, C] deinterleaving
        LocalTensor<uint32_t> gOff = gatherOffBuf.Get<uint32_t>();
        for (int32_t c = 0; c < cAlign; ++c) {
            gOff.SetValue(c, static_cast<uint32_t>(c * 9 * sizeof(float)));
        }
        PipeBarrier<PIPE_ALL>();

        LocalTensor<float> xRaw = xRawBuf.Get<float>();
        LocalTensor<float> A = aIrrepBuf.Get<float>();
        LocalTensor<float> prod = prodBuf.Get<float>();
        LocalTensor<float> prod2 = prod2Buf.Get<float>();
        LocalTensor<float> pathAcc = pathAccBuf.Get<float>();
        LocalTensor<float> outU = outBuf.Get<float>();
        LocalTensor<int32_t> spU = spBuf.Get<int32_t>();

        // 4. Process nodes in batches of SP_BATCH for batched species DMA
        for (int64_t nBase = nStart; nBase < nEnd; nBase += SP_BATCH) {
            int64_t bLen = nEnd - nBase;
            if (bLen > SP_BATCH) bLen = SP_BATCH;
            DataCopyPad(spU, spGm[nBase], {1, static_cast<uint32_t>(bLen * sizeof(int32_t)), 0, 0, 0}, padI);
            PipeBarrier<PIPE_ALL>();

            for (int64_t bi = 0; bi < bLen; ++bi) {
                int64_t n = nBase + bi;
                int32_t sp = spU.GetValue(static_cast<int32_t>(bi));

                DataCopyPad(xRaw, xGm[n * C * 9], {1, static_cast<uint32_t>(c32 * 9 * sizeof(float)), 0, 0, 0}, padF);
                PipeBarrier<PIPE_ALL>();

                // Hardware vector Gather deinterleave: xRaw[C, 9] -> A[9, C] in 9 vector instructions!
                for (int32_t m = 0; m < 9; ++m) {
                    Gather(A[m * cAlign], xRaw, gOff, static_cast<uint32_t>(m * sizeof(float)), cAlign);
                }
                PipeBarrier<PIPE_V>();

                // Body-order 1: out = w1[sp] * A[0]
                Mul(outU, w1U[sp * cAlign], A[0], cAlign);
                PipeBarrier<PIPE_V>();

                // Body-order 2: group by path k in 0..K2-1 (reduces weight muls by 3x)
                for (int32_t k = 0; k < K2; ++k) {
                    bool first = true;
                    for (int32_t p = 0; p < P2; ++p) {
                        if (c2k[p] != k) continue;
                        Mul(prod, A[c2m1[p] * cAlign], A[c2m2[p] * cAlign], cAlign);
                        PipeBarrier<PIPE_V>();
                        if (first) {
                            Muls(pathAcc, prod, c2v[p], cAlign);
                            first = false;
                        } else {
                            Axpy(pathAcc, prod, c2v[p], cAlign);
                        }
                        PipeBarrier<PIPE_V>();
                    }
                    if (!first) {
                        Mul(prod, pathAcc, w2U[(sp * K2 + k) * cAlign], cAlign);
                        PipeBarrier<PIPE_V>();
                        Add(outU, outU, prod, cAlign);
                        PipeBarrier<PIPE_V>();
                    }
                }

                // Body-order 3: group by path k in 0..K3-1 (reduces weight muls by 9x)
                for (int32_t k = 0; k < K3; ++k) {
                    bool first = true;
                    for (int32_t p = 0; p < P3; ++p) {
                        if (c3k[p] != k) continue;
                        Mul(prod, A[c3m1[p] * cAlign], A[c3m2[p] * cAlign], cAlign);
                        PipeBarrier<PIPE_V>();
                        Mul(prod2, prod, A[c3m3[p] * cAlign], cAlign);
                        PipeBarrier<PIPE_V>();
                        if (first) {
                            Muls(pathAcc, prod2, c3v[p], cAlign);
                            first = false;
                        } else {
                            Axpy(pathAcc, prod2, c3v[p], cAlign);
                        }
                        PipeBarrier<PIPE_V>();
                    }
                    if (!first) {
                        Mul(prod, pathAcc, w3U[(sp * K3 + k) * cAlign], cAlign);
                        PipeBarrier<PIPE_V>();
                        Add(outU, outU, prod, cAlign);
                        PipeBarrier<PIPE_V>();
                    }
                }

                PipeBarrier<PIPE_ALL>();
                DataCopyPad(outGm[n * C], outU, {1, static_cast<uint32_t>(c32 * sizeof(float)), 0, 0, 0});
                PipeBarrier<PIPE_ALL>();
            }
        }
    }

private:
    TPipe pipe;
    TBuf<QuePosition::VECCALC> w1Buf, w2Buf, w3Buf;
    TBuf<QuePosition::VECCALC> xRawBuf, aIrrepBuf, prodBuf, prod2Buf, pathAccBuf, outBuf;
    TBuf<QuePosition::VECCALC> gatherOffBuf, spBuf, cgTmpIntBuf, cgTmpFltBuf;

    GlobalTensor<float> xGm, w3Gm, w2Gm, w1Gm, cg3ValGm, cg2ValGm, outGm;
    GlobalTensor<int32_t> spGm, cg3IdxGm, cg3PathGm, cg2IdxGm, cg2PathGm;
    int64_t N, C, S, K3, K2, P3, P2;
    int32_t c32, cAlign;
};

extern "C" __global__ __aicore__ void mace_symmetric_contraction_kernel(
    GM_ADDR node_feats, GM_ADDR node_species,
    GM_ADDR w3, GM_ADDR w2, GM_ADDR w1,
    GM_ADDR cg3_idx, GM_ADDR cg3_path, GM_ADDR cg3_val,
    GM_ADDR cg2_idx, GM_ADDR cg2_path, GM_ADDR cg2_val,
    GM_ADDR out,
    int64_t N, int64_t C, int64_t S, int64_t K3, int64_t K2, int64_t P3, int64_t P2) {
    MaceSymContractOracle op;
    op.Init(node_feats, node_species, w3, w2, w1,
            cg3_idx, cg3_path, cg3_val, cg2_idx, cg2_path, cg2_val,
            out, N, C, S, K3, K2, P3, P2);
    op.Process();
}

void launch_mace_symmetric_contraction(
    uint32_t blockDim, void* stream,
    void* node_feats, void* node_species,
    void* w3, void* w2, void* w1,
    void* cg3_idx, void* cg3_path, void* cg3_val,
    void* cg2_idx, void* cg2_path, void* cg2_val,
    void* out,
    int64_t N, int64_t C, int64_t S, int64_t K3, int64_t K2, int64_t P3, int64_t P2) {
    mace_symmetric_contraction_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(node_feats), reinterpret_cast<uint8_t*>(node_species),
        reinterpret_cast<uint8_t*>(w3), reinterpret_cast<uint8_t*>(w2), reinterpret_cast<uint8_t*>(w1),
        reinterpret_cast<uint8_t*>(cg3_idx), reinterpret_cast<uint8_t*>(cg3_path), reinterpret_cast<uint8_t*>(cg3_val),
        reinterpret_cast<uint8_t*>(cg2_idx), reinterpret_cast<uint8_t*>(cg2_path), reinterpret_cast<uint8_t*>(cg2_val),
        reinterpret_cast<uint8_t*>(out), N, C, S, K3, K2, P3, P2);
}
KERNEL_EOF

cat << 'SOL_EOF' > solution.py
import torch
import torch_npu
import c2a_ext

def mace_symmetric_contraction(
    node_feats: torch.Tensor,
    node_species: torch.Tensor,
    w3: torch.Tensor,
    w2: torch.Tensor,
    w1: torch.Tensor,
    cg3_idx: torch.Tensor,
    cg3_path: torch.Tensor,
    cg3_val: torch.Tensor,
    cg2_idx: torch.Tensor,
    cg2_path: torch.Tensor,
    cg2_val: torch.Tensor,
) -> torch.Tensor:
    return c2a_ext.mace_symmetric_contraction(
        node_feats, node_species, w3, w2, w1,
        cg3_idx, cg3_path, cg3_val, cg2_idx, cg2_path, cg2_val,
    )
SOL_EOF

bash build.sh
python3 dev_bench.py
