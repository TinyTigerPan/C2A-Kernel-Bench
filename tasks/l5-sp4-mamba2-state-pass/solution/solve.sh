#!/usr/bin/env bash
set -euo pipefail
cd /workspace

cat << 'KERNEL_EOF' > csrc/kernel.cpp
#include "kernel_operator.h"
#include <cstdint>

using namespace AscendC;

constexpr int32_t MAX_PN = 4096; // 64 * 64 = 16 KB
constexpr int32_t STATE_TILE = 1024;

class Mamba2StatePrefixOracle {
public:
    __aicore__ inline void Init(
        GM_ADDR all_states, GM_ADDR all_decays, GM_ADDR h_init, GM_ADDR final_state,
        int64_t W, int64_t BH, int64_t PN, int64_t rank) {
        statesGm.SetGlobalBuffer((__gm__ float*)all_states, W * BH * PN);
        decaysGm.SetGlobalBuffer((__gm__ float*)all_decays, W * BH);
        hInitGm.SetGlobalBuffer((__gm__ float*)h_init, BH * PN);
        finalGm.SetGlobalBuffer((__gm__ float*)final_state, BH * PN);
        this->W = W;
        this->BH = BH;
        this->PN = PN;
        this->rank = rank;

        pipe.InitBuffer(decBuf, 8 * sizeof(float));
        pipe.InitBuffer(accBuf, STATE_TILE * sizeof(float));
        pipe.InitBuffer(stBuf, STATE_TILE * sizeof(float));
    }

    __aicore__ inline void Process() {
        int64_t cid = GetBlockIdx();
        int64_t cnum = GetBlockNum();
        LocalTensor<float> decUb = decBuf.Get<float>();
        LocalTensor<float> acc = accBuf.Get<float>();
        LocalTensor<float> st = stBuf.Get<float>();

        DataCopyExtParams dCp{1, static_cast<uint32_t>(sizeof(float)), 0, 0, 0};
        DataCopyPadExtParams<float> dPp{false, 0, 0, 0.0f};

        for (int64_t bh = cid; bh < BH; bh += cnum) {
            float decays[8];
            for (int64_t r = 0; r <= rank; ++r) {
                DataCopyPad(decUb, decaysGm[r * BH + bh], dCp, dPp);
                PipeBarrier<PIPE_ALL>();
                decays[r] = decUb.GetValue(0);
            }
            for (int64_t off = 0; off < PN; off += STATE_TILE) {
                int64_t cur = PN - off;
                if (cur > STATE_TILE) cur = STATE_TILE;
                Duplicate(acc, 0.0f, cur);
                PipeBarrier<PIPE_V>();
                for (int64_t r = 0; r < rank; ++r) {
                    DataCopy(st, statesGm[(r * BH + bh) * PN + off], cur);
                    PipeBarrier<PIPE_ALL>();
                    Muls(acc, acc, decays[r], cur);
                    PipeBarrier<PIPE_V>();
                    Add(acc, acc, st, cur);
                    PipeBarrier<PIPE_V>();
                }
                PipeBarrier<PIPE_ALL>();
                DataCopy(hInitGm[bh * PN + off], acc, cur);
                DataCopy(st, statesGm[(rank * BH + bh) * PN + off], cur);
                PipeBarrier<PIPE_ALL>();
                Muls(acc, acc, decays[rank], cur);
                PipeBarrier<PIPE_V>();
                Add(acc, acc, st, cur);
                PipeBarrier<PIPE_ALL>();
                DataCopy(finalGm[bh * PN + off], acc, cur);
                PipeBarrier<PIPE_ALL>();
            }
        }
    }
private:
    TPipe pipe;
    TBuf<TPosition::VECCALC> decBuf, accBuf, stBuf;
    GlobalTensor<float> statesGm, decaysGm, hInitGm, finalGm;
    int64_t W, BH, PN, rank;
};

class Mamba2BoundaryCorrectOracle {
public:
    __aicore__ inline void Init(
        GM_ADDR y_local, GM_ADDR C_local, GM_ADDR dA_cumsum, GM_ADDR h_init, GM_ADDR y_global,
        int64_t B, int64_t S, int64_t H, int64_t P, int64_t N_st) {
        yLocGm.SetGlobalBuffer((__gm__ float*)y_local, B * S * H * P);
        cLocGm.SetGlobalBuffer((__gm__ float*)C_local, B * S * H * N_st);
        dAGm.SetGlobalBuffer((__gm__ float*)dA_cumsum, B * S * H);
        hInitGm.SetGlobalBuffer((__gm__ float*)h_init, B * H * P * N_st);
        yGlobGm.SetGlobalBuffer((__gm__ float*)y_global, B * S * H * P);
        this->B = B;
        this->S = S;
        this->H = H;
        this->P = P;
        this->N_st = N_st;

        // P=64, N_st=64 -> h_init[b,h] is 4096 floats (16 KB) completely resident in UB!
        pipe.InitBuffer(hBuf, MAX_PN * sizeof(float));
        pipe.InitBuffer(cBuf, 64 * sizeof(float));
        pipe.InitBuffer(cRep8Buf, 512 * sizeof(float));
        pipe.InitBuffer(prodBuf, 512 * sizeof(float));
        pipe.InitBuffer(corrBuf, 64 * sizeof(float));
        pipe.InitBuffer(yBuf, 64 * sizeof(float));
        pipe.InitBuffer(daBuf, 8 * sizeof(float));
        pipe.InitBuffer(expBuf, 8 * sizeof(float));
    }

    __aicore__ inline void Process() {
        int64_t cid = GetBlockIdx();
        int64_t cnum = GetBlockNum();
        int64_t BH = B * H;
        int64_t PN = P * N_st;
        // Partition (b, h, s_blk) across AIV cores so even small B*H saturates all 40 cores
        int64_t sBlk = 32;
        int64_t numSBlks = (S + sBlk - 1) / sBlk;
        int64_t totalTasks = BH * numSBlks;

        LocalTensor<float> hUb = hBuf.Get<float>();
        LocalTensor<float> cUb = cBuf.Get<float>();
        LocalTensor<float> cRep8 = cRep8Buf.Get<float>();
        LocalTensor<float> prod = prodBuf.Get<float>();
        LocalTensor<float> corr = corrBuf.Get<float>();
        LocalTensor<float> yUb = yBuf.Get<float>();
        LocalTensor<float> daUb = daBuf.Get<float>();
        LocalTensor<float> expUb = expBuf.Get<float>();

        DataCopyExtParams daCp{1, static_cast<uint32_t>(sizeof(float)), 0, 0, 0};
        DataCopyPadExtParams<float> daPp{false, 0, 0, 0.0f};

        for (int64_t task = cid; task < totalTasks; task += cnum) {
            int64_t bh = task / numSBlks;
            int64_t sb = task % numSBlks;
            int64_t b = bh / H;
            int64_t h = bh % H;
            int64_t sStart = sb * sBlk;
            int64_t sEnd = sStart + sBlk;
            if (sEnd > S) sEnd = S;

            // Load h_init[b, h, :, :] once into UB (16 KB)
            DataCopy(hUb, hInitGm[bh * PN], PN);
            PipeBarrier<PIPE_ALL>();

            for (int64_t s = sStart; s < sEnd; ++s) {
                int64_t bsh = (b * S + s) * H + h;
                DataCopy(cUb, cLocGm[bsh * N_st], N_st);
                DataCopy(yUb, yLocGm[bsh * P], P);
                DataCopyPad(daUb, dAGm[bsh], daCp, daPp);
                PipeBarrier<PIPE_ALL>();

                Exp(expUb, daUb, 8);
                // Replicate cUb (64 floats) 8 times into cRep8 (512 floats)
                for (int32_t r = 0; r < 8; ++r) {
                    Adds(cRep8[r * 64], cUb, 0.0f, 64);
                }
                PipeBarrier<PIPE_ALL>();
                float scale = expUb.GetValue(0);

                // Compute P=64 dot products in 8 groups of 8 using WholeReduceSum (N_st=64 = 1 repeat!)
                for (int32_t g = 0; g < 8; ++g) {
                    Mul(prod, hUb[g * 512], cRep8, 512);
                    PipeBarrier<PIPE_V>();
                    WholeReduceSum<float>(corr[g * 8], prod, 64, 8, 1, 1, 8);
                    PipeBarrier<PIPE_V>();
                }
                Axpy(yUb, corr, scale, P);
                PipeBarrier<PIPE_ALL>();
                DataCopy(yGlobGm[bsh * P], yUb, P);
                PipeBarrier<PIPE_ALL>();
            }
        }
    }
private:
    TPipe pipe;
    TBuf<TPosition::VECCALC> hBuf, cBuf, cRep8Buf, prodBuf, corrBuf, yBuf, daBuf, expBuf;
    GlobalTensor<float> yLocGm, cLocGm, dAGm, hInitGm, yGlobGm;
    int64_t B, S, H, P, N_st;
};

extern "C" __global__ __aicore__ void mamba2_state_prefix_kernel(
    GM_ADDR all_states, GM_ADDR all_decays, GM_ADDR h_init, GM_ADDR final_state,
    int64_t W, int64_t BH, int64_t PN, int64_t rank) {
    Mamba2StatePrefixOracle op;
    op.Init(all_states, all_decays, h_init, final_state, W, BH, PN, rank);
    op.Process();
}

extern "C" __global__ __aicore__ void mamba2_boundary_correct_kernel(
    GM_ADDR y_local, GM_ADDR C_local, GM_ADDR dA_cumsum, GM_ADDR h_init, GM_ADDR y_global,
    int64_t B, int64_t S, int64_t H, int64_t P, int64_t N_st) {
    Mamba2BoundaryCorrectOracle op;
    op.Init(y_local, C_local, dA_cumsum, h_init, y_global, B, S, H, P, N_st);
    op.Process();
}

void launch_mamba2_state_prefix(uint32_t blockDim, void* stream,
                                void* all_states, void* all_decays, void* h_init, void* final_state,
                                int64_t W, int64_t BH, int64_t PN, int64_t rank) {
    mamba2_state_prefix_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(all_states), reinterpret_cast<uint8_t*>(all_decays),
        reinterpret_cast<uint8_t*>(h_init), reinterpret_cast<uint8_t*>(final_state),
        W, BH, PN, rank);
}

void launch_mamba2_boundary_correct(uint32_t blockDim, void* stream,
                                    void* y_local, void* C_local, void* dA_cumsum, void* h_init, void* y_global,
                                    int64_t B, int64_t S, int64_t H, int64_t P, int64_t N_st) {
    mamba2_boundary_correct_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(y_local), reinterpret_cast<uint8_t*>(C_local),
        reinterpret_cast<uint8_t*>(dA_cumsum), reinterpret_cast<uint8_t*>(h_init),
        reinterpret_cast<uint8_t*>(y_global), B, S, H, P, N_st);
}
KERNEL_EOF

cat << 'BIND_EOF' > csrc/binding.cpp
#include <pybind11/pybind11.h>
#include <torch/extension.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include <cstdint>
#include <tuple>

void launch_mamba2_state_prefix(uint32_t blockDim, void* stream,
                                void* all_states, void* all_decays, void* h_init, void* final_state,
                                int64_t W, int64_t BH, int64_t PN, int64_t rank);
void launch_mamba2_boundary_correct(uint32_t blockDim, void* stream,
                                    void* y_local, void* C_local, void* dA_cumsum, void* h_init, void* y_global,
                                    int64_t B, int64_t S, int64_t H, int64_t P, int64_t N_st);

std::tuple<torch::Tensor, torch::Tensor> mamba2_state_prefix_op(
    torch::Tensor all_states, torch::Tensor all_decays, int64_t rank) {
    int64_t W = all_states.size(0);
    int64_t B = all_states.size(1);
    int64_t H = all_states.size(2);
    int64_t P = all_states.size(3);
    int64_t N_st = all_states.size(4);
    int64_t BH = B * H;
    int64_t PN = P * N_st;
    auto h_init = torch::empty({B, H, P, N_st}, all_states.options());
    auto final_state = torch::empty({B, H, P, N_st}, all_states.options());
    auto stream = c10_npu::getCurrentNPUStream().stream();
    uint32_t blockDim = static_cast<uint32_t>(std::min<int64_t>(BH, 40));
    launch_mamba2_state_prefix(blockDim, stream,
                               all_states.data_ptr(), all_decays.data_ptr(),
                               h_init.data_ptr(), final_state.data_ptr(),
                               W, BH, PN, rank);
    return {h_init, final_state};
}

torch::Tensor mamba2_boundary_correct_op(
    torch::Tensor y_local, torch::Tensor C_local, torch::Tensor dA_cumsum, torch::Tensor h_init) {
    int64_t B = y_local.size(0);
    int64_t S = y_local.size(1);
    int64_t H = y_local.size(2);
    int64_t P = y_local.size(3);
    int64_t N_st = C_local.size(3);
    auto y_global = torch::empty_like(y_local);
    if (S == 0 || B == 0) return y_global;
    auto stream = c10_npu::getCurrentNPUStream().stream();
    int64_t totalTasks = B * H * ((S + 31) / 32);
    uint32_t blockDim = static_cast<uint32_t>(std::min<int64_t>(totalTasks, 40));
    launch_mamba2_boundary_correct(blockDim, stream,
                                   y_local.data_ptr(), C_local.data_ptr(),
                                   dA_cumsum.data_ptr(), h_init.data_ptr(),
                                   y_global.data_ptr(), B, S, H, P, N_st);
    return y_global;
}

PYBIND11_MODULE(c2a_ext, m) {
    m.def("mamba2_state_prefix", &mamba2_state_prefix_op, "Mamba-2 State Prefix Scan");
    m.def("mamba2_boundary_correct", &mamba2_boundary_correct_op, "Mamba-2 Boundary Correction");
}
BIND_EOF

cat << 'SOL_EOF' > solution.py
import torch
import torch_npu  # noqa: F401
import torch.distributed as dist
import c2a_ext

def sp4_mamba2_state_pass(
    y_local: torch.Tensor,
    C_local: torch.Tensor,
    dA_cumsum_local: torch.Tensor,
    chunk_state_local: torch.Tensor,
    chunk_decay_local: torch.Tensor,
    group=None,
) -> tuple[torch.Tensor, torch.Tensor]:
    world = dist.get_world_size(group)
    rank = dist.get_rank(group)
    B, H, P, N_st = chunk_state_local.shape
    dev = y_local.device

    all_states = torch.empty((world, B, H, P, N_st), dtype=chunk_state_local.dtype, device=dev)
    all_decays = torch.empty((world, B, H), dtype=chunk_decay_local.dtype, device=dev)
    dist.all_gather_into_tensor(all_states, chunk_state_local.contiguous(), group=group)
    dist.all_gather_into_tensor(all_decays, chunk_decay_local.contiguous(), group=group)

    h_init, final_state = c2a_ext.mamba2_state_prefix(all_states, all_decays, int(rank))
    if y_local.size(1) == 0:
        return y_local.clone(), final_state
    if rank == 0:
        return y_local.clone(), final_state
    y_global = c2a_ext.mamba2_boundary_correct(
        y_local.contiguous(), C_local.contiguous(), dA_cumsum_local.contiguous(), h_init
    )
    return y_global, final_state
SOL_EOF

bash build.sh
