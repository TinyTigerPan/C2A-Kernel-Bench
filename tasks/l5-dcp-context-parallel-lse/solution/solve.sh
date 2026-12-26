#!/usr/bin/env bash
set -euo pipefail
cd /workspace

cat << 'KERN_EOF' > csrc/kernel.cpp
#include "kernel_operator.h"
#include <cstdint>

using namespace AscendC;

constexpr int32_t ROW_TILE = 8;
constexpr int32_t MAX_WORLD = 8;
constexpr int32_t MAX_D = 256;

class DcpLseMergeOracle {
public:
    __aicore__ inline void Init(
        GM_ADDR all_out, GM_ADDR all_lse,
        GM_ADDR merged_out, GM_ADDR merged_lse,
        int64_t world, int64_t N_rows, int64_t D) {
        this->world = world;
        this->N_rows = N_rows;
        this->D = D;
        outGm.SetGlobalBuffer((__gm__ bfloat16_t*)all_out, world * N_rows * D);
        lseGm.SetGlobalBuffer((__gm__ float*)all_lse, world * N_rows);
        mergedOutGm.SetGlobalBuffer((__gm__ bfloat16_t*)merged_out, N_rows * D);
        mergedLseGm.SetGlobalBuffer((__gm__ float*)merged_lse, N_rows);

        pipe.InitBuffer(lseInBuf, MAX_WORLD * ROW_TILE * sizeof(float));
        pipe.InitBuffer(expInBuf, ROW_TILE * MAX_WORLD * sizeof(float));
        pipe.InitBuffer(expOutBuf, ROW_TILE * MAX_WORLD * sizeof(float));
        pipe.InitBuffer(lnInBuf, ROW_TILE * sizeof(float));
        pipe.InitBuffer(lnOutBuf, ROW_TILE * sizeof(float));
        pipe.InitBuffer(outLseBuf, ROW_TILE * sizeof(float));

        pipe.InitBuffer(bf16Buf, ROW_TILE * MAX_D * sizeof(bfloat16_t));
        pipe.InitBuffer(fp32Buf, ROW_TILE * MAX_D * sizeof(float));
        pipe.InitBuffer(accBuf, ROW_TILE * MAX_D * sizeof(float));
    }

    __aicore__ inline void Process() {
        int64_t cid = GetBlockIdx();
        int64_t cnum = GetBlockNum();
        int64_t totalTiles = (N_rows + ROW_TILE - 1) / ROW_TILE;

        LocalTensor<float> lseIn = lseInBuf.Get<float>();
        LocalTensor<float> expIn = expInBuf.Get<float>();
        LocalTensor<float> expOut = expOutBuf.Get<float>();
        LocalTensor<float> lnIn = lnInBuf.Get<float>();
        LocalTensor<float> lnOut = lnOutBuf.Get<float>();
        LocalTensor<float> outLse = outLseBuf.Get<float>();

        LocalTensor<bfloat16_t> bf16Ub = bf16Buf.Get<bfloat16_t>();
        LocalTensor<float> fp32Ub = fp32Buf.Get<float>();
        LocalTensor<float> accUb = accBuf.Get<float>();

        uint32_t negInfBits = 0xff800000u;
        float negInfVal = *reinterpret_cast<float*>(&negInfBits);

        for (int64_t t = cid; t < totalTiles; t += cnum) {
            int64_t rowStart = t * ROW_TILE;
            int64_t curRows = N_rows - rowStart;
            if (curRows > ROW_TILE) curRows = ROW_TILE;

            DataCopyExtParams lseCopyParams{1, static_cast<uint32_t>(curRows * sizeof(float)), 0, 0, 0};
            DataCopyPadExtParams<float> lsePadParams{false, 0, 0, 0.0f};
            for (int64_t r = 0; r < world; ++r) {
                DataCopyPad(lseIn[r * ROW_TILE], lseGm[r * N_rows + rowStart], lseCopyParams, lsePadParams);
            }
            PipeBarrier<PIPE_ALL>();

            float maxLse[ROW_TILE];
            uint8_t anyValid[ROW_TILE];
            uint8_t isValid[ROW_TILE][MAX_WORLD];

            for (int32_t k = 0; k < ROW_TILE; ++k) {
                maxLse[k] = -1e30f;
                anyValid[k] = 0;
                for (int32_t r = 0; r < MAX_WORLD; ++r) {
                    isValid[k][r] = 0;
                    expIn.SetValue(k * MAX_WORLD + r, -88.0f);
                }
                if (k < curRows) {
                    for (int64_t r = 0; r < world; ++r) {
                        float v = lseIn.GetValue(r * ROW_TILE + k);
                        if (v > -1e30f) {
                            if (!anyValid[k] || v > maxLse[k]) {
                                maxLse[k] = v;
                            }
                            anyValid[k] = 1;
                            isValid[k][r] = 1;
                        }
                    }
                    if (anyValid[k]) {
                        for (int64_t r = 0; r < world; ++r) {
                            if (isValid[k][r]) {
                                float v = lseIn.GetValue(r * ROW_TILE + k);
                                expIn.SetValue(k * MAX_WORLD + r, v - maxLse[k]);
                            }
                        }
                    }
                }
            }
            PipeBarrier<PIPE_ALL>();
            Exp(expOut, expIn, ROW_TILE * MAX_WORLD);
            PipeBarrier<PIPE_ALL>();

            float normW[ROW_TILE][MAX_WORLD];
            for (int32_t k = 0; k < ROW_TILE; ++k) {
                float sumW = 0.0f;
                if (k < curRows && anyValid[k]) {
                    for (int64_t r = 0; r < world; ++r) {
                        float w = isValid[k][r] ? expOut.GetValue(k * MAX_WORLD + r) : 0.0f;
                        normW[k][r] = w;
                        sumW += w;
                    }
                    float invSum = 1.0f / sumW;
                    for (int64_t r = 0; r < world; ++r) {
                        normW[k][r] *= invSum;
                    }
                    lnIn.SetValue(k, sumW);
                } else {
                    for (int64_t r = 0; r < world; ++r) {
                        normW[k][r] = 0.0f;
                    }
                    lnIn.SetValue(k, 1.0f);
                }
            }
            PipeBarrier<PIPE_ALL>();
            Ln(lnOut, lnIn, ROW_TILE);
            PipeBarrier<PIPE_ALL>();

            for (int32_t k = 0; k < curRows; ++k) {
                if (anyValid[k]) {
                    outLse.SetValue(k, maxLse[k] + lnOut.GetValue(k));
                } else {
                    outLse.SetValue(k, negInfVal);
                }
            }
            PipeBarrier<PIPE_ALL>();
            DataCopyPad(mergedLseGm[rowStart], outLse, lseCopyParams);

            int32_t totalElems = static_cast<int32_t>(curRows * D);
            Duplicate(accUb, 0.0f, totalElems);
            PipeBarrier<PIPE_V>();

            for (int64_t r = 0; r < world; ++r) {
                DataCopy(bf16Ub, outGm[(r * N_rows + rowStart) * D], totalElems);
                PipeBarrier<PIPE_ALL>();
                Cast(fp32Ub, bf16Ub, RoundMode::CAST_NONE, totalElems);
                PipeBarrier<PIPE_V>();
                for (int32_t k = 0; k < curRows; ++k) {
                    float w = normW[k][r];
                    if (w != 0.0f) {
                        Axpy(accUb[k * D], fp32Ub[k * D], w, static_cast<int32_t>(D));
                    }
                }
                PipeBarrier<PIPE_ALL>();
            }

            Cast(bf16Ub, accUb, RoundMode::CAST_RINT, totalElems);
            PipeBarrier<PIPE_ALL>();
            DataCopy(mergedOutGm[rowStart * D], bf16Ub, totalElems);
            PipeBarrier<PIPE_ALL>();
        }
    }

private:
    TPipe pipe;
    TBuf<TPosition::VECCALC> lseInBuf, expInBuf, expOutBuf, lnInBuf, lnOutBuf, outLseBuf;
    TBuf<TPosition::VECCALC> bf16Buf, fp32Buf, accBuf;
    GlobalTensor<bfloat16_t> outGm, mergedOutGm;
    GlobalTensor<float> lseGm, mergedLseGm;
    int64_t world, N_rows, D;
};

extern "C" __global__ __aicore__ void dcp_lse_merge_kernel(
    GM_ADDR all_out, GM_ADDR all_lse,
    GM_ADDR merged_out, GM_ADDR merged_lse,
    int64_t world, int64_t N_rows, int64_t D) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    DcpLseMergeOracle op;
    op.Init(all_out, all_lse, merged_out, merged_lse, world, N_rows, D);
    op.Process();
}

void launch_dcp_lse_merge(uint32_t blockDim, void* stream,
                          void* all_out, void* all_lse,
                          void* merged_out, void* merged_lse,
                          int64_t world, int64_t N_rows, int64_t D) {
    dcp_lse_merge_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(all_out), reinterpret_cast<uint8_t*>(all_lse),
        reinterpret_cast<uint8_t*>(merged_out), reinterpret_cast<uint8_t*>(merged_lse),
        world, N_rows, D);
}
KERN_EOF

cat << 'BIND_EOF' > csrc/binding.cpp
#include <pybind11/pybind11.h>
#include <torch/extension.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include <algorithm>
#include <cstdint>
#include <tuple>

void launch_dcp_lse_merge(uint32_t blockDim, void* stream,
                          void* all_out, void* all_lse,
                          void* merged_out, void* merged_lse,
                          int64_t world, int64_t N_rows, int64_t D);

std::tuple<torch::Tensor, torch::Tensor> dcp_lse_merge_op(
    torch::Tensor all_out, torch::Tensor all_lse) {
    int64_t world = all_out.size(0);
    int64_t D = all_out.size(-1);
    auto out_sizes = all_out.sizes().slice(1);
    auto lse_sizes = all_lse.sizes().slice(1);
    auto merged_out = torch::empty(out_sizes, all_out.options());
    auto merged_lse = torch::empty(lse_sizes, all_lse.options());
    int64_t N_rows = merged_lse.numel();
    if (N_rows == 0) return {merged_out, merged_lse};
    int64_t totalTiles = (N_rows + 7) / 8;
    uint32_t blockDim = static_cast<uint32_t>(std::min<int64_t>(totalTiles, 40));
    auto stream = c10_npu::getCurrentNPUStream().stream();
    launch_dcp_lse_merge(blockDim, stream,
                         all_out.data_ptr(), all_lse.data_ptr(),
                         merged_out.data_ptr(), merged_lse.data_ptr(),
                         world, N_rows, D);
    return {merged_out, merged_lse};
}

PYBIND11_MODULE(c2a_ext, m) {
    m.def("dcp_lse_merge", &dcp_lse_merge_op, "Ascend C DCP Online-LSE Merge");
}
BIND_EOF

cat << 'SOL_EOF' > solution.py
import torch
import torch_npu  # noqa: F401
import torch.distributed as dist
import c2a_ext

def dcp_context_parallel_lse(
    local_out: torch.Tensor,
    local_lse: torch.Tensor,
    group=None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if local_lse.numel() == 0:
        return torch.empty_like(local_out), torch.empty_like(local_lse)
    world = dist.get_world_size(group)
    all_out = torch.empty((world,) + tuple(local_out.shape), dtype=local_out.dtype, device=local_out.device)
    all_lse = torch.empty((world,) + tuple(local_lse.shape), dtype=local_lse.dtype, device=local_lse.device)
    dist.all_gather_into_tensor(all_out, local_out, group=group)
    dist.all_gather_into_tensor(all_lse, local_lse, group=group)
    return c2a_ext.dcp_lse_merge(all_out, all_lse)
SOL_EOF

bash build.sh
