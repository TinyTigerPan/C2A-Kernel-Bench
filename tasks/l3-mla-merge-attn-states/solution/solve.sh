#!/usr/bin/env bash
set -euo pipefail
cd /workspace
mkdir -p csrc

cat << 'KERNEL_EOF' > csrc/kernel.cpp
#include "kernel_operator.h"
#include <cstdint>

using namespace AscendC;

constexpr int32_t H_TILE = 8;
constexpr int32_t MAX_K = 16;
constexpr int32_t MAX_D = 512;

union U32F32 {
    uint32_t u;
    float f;
};

class MlaMergeAttnStatesOracle {
public:
    __aicore__ inline MlaMergeAttnStatesOracle() {}

    __aicore__ inline void Init(
        GM_ADDR split_out, GM_ADDR split_lse,
        GM_ADDR merged_out, GM_ADDR merged_lse,
        int64_t B, int32_t K, int32_t H, int32_t D) {
        this->B = B;
        this->K = K;
        this->H = H;
        this->D = D;
        splitOutGm.SetGlobalBuffer((__gm__ bfloat16_t*)split_out, B * K * H * D);
        splitLseGm.SetGlobalBuffer((__gm__ float*)split_lse, B * K * H);
        mergedOutGm.SetGlobalBuffer((__gm__ bfloat16_t*)merged_out, B * H * D);
        mergedLseGm.SetGlobalBuffer((__gm__ float*)merged_lse, B * H);

        pipe.InitBuffer(lseBuf, MAX_K * H_TILE * sizeof(float));
        pipe.InitBuffer(diffBuf, MAX_K * H_TILE * sizeof(float));
        pipe.InitBuffer(wBuf, MAX_K * H_TILE * sizeof(float));
        pipe.InitBuffer(sumBuf, H_TILE * sizeof(float));
        pipe.InitBuffer(lnZBuf, H_TILE * sizeof(float));
        pipe.InitBuffer(outLseBuf, H_TILE * sizeof(float));

        pipe.InitBuffer(inBfBuf, H_TILE * MAX_D * sizeof(bfloat16_t));
        pipe.InitBuffer(inFBuf, H_TILE * MAX_D * sizeof(float));
        pipe.InitBuffer(accBuf, H_TILE * MAX_D * sizeof(float));
        pipe.InitBuffer(outBfBuf, H_TILE * MAX_D * sizeof(bfloat16_t));
    }

    __aicore__ inline void Process() {
        int64_t cid = GetBlockIdx();
        int64_t cnum = GetBlockNum();
        int32_t hTiles = (H + H_TILE - 1) / H_TILE;
        int64_t totalTasks = B * hTiles;

        LocalTensor<float> lse = lseBuf.Get<float>();
        LocalTensor<float> diff = diffBuf.Get<float>();
        LocalTensor<float> w = wBuf.Get<float>();
        LocalTensor<float> sumW = sumBuf.Get<float>();
        LocalTensor<float> lnZ = lnZBuf.Get<float>();
        LocalTensor<float> outLse = outLseBuf.Get<float>();
        LocalTensor<bfloat16_t> inBf = inBfBuf.Get<bfloat16_t>();
        LocalTensor<float> inF = inFBuf.Get<float>();
        LocalTensor<float> acc = accBuf.Get<float>();
        LocalTensor<bfloat16_t> outBf = outBfBuf.Get<bfloat16_t>();

        U32F32 negInfU;
        negInfU.u = 0xFF800000u;
        float negInf = negInfU.f;

        uint8_t validMask[MAX_K * H_TILE];
        float maxLse[H_TILE];
        uint8_t allEmpty[H_TILE];
        float normW[MAX_K * H_TILE];

        for (int64_t tid = cid; tid < totalTasks; tid += cnum) {
            int64_t b = tid / hTiles;
            int32_t ht = static_cast<int32_t>(tid % hTiles);
            int32_t h0 = ht * H_TILE;
            int32_t curH = (H - h0) < H_TILE ? (H - h0) : H_TILE;

            // Load split_lse[b, 0..K-1, h0..h0+curH-1] via DataCopyPad (handles any H)
            DataCopyExtParams lseCopyParams{1, static_cast<uint32_t>(curH * sizeof(float)), 0, 0, 0};
            DataCopyPadExtParams<float> lsePadParams{false, 0, 0, 0.0f};
            for (int32_t k = 0; k < K; ++k) {
                int64_t off = (b * K + k) * H + h0;
                DataCopyPad(lse[k * H_TILE], splitLseGm[off], lseCopyParams, lsePadParams);
            }
            PipeBarrier<PIPE_ALL>();

            // Find finite max per head and prepare safe diffs for vector Exp
            for (int32_t hh = 0; hh < H_TILE; ++hh) {
                maxLse[hh] = -1e38f;
                allEmpty[hh] = 1;
            }
            for (int32_t k = 0; k < K; ++k) {
                for (int32_t hh = 0; hh < H_TILE; ++hh) {
                    int32_t idx = k * H_TILE + hh;
                    if (hh < curH) {
                        float v = lse.GetValue(idx);
                        U32F32 u; u.f = v;
                        uint32_t expBits = (u.u >> 23) & 0xFFu;
                        if (expBits != 0xFFu) {
                            validMask[idx] = 1;
                            if (allEmpty[hh] || v > maxLse[hh]) {
                                maxLse[hh] = v;
                            }
                            allEmpty[hh] = 0;
                        } else {
                            validMask[idx] = 0;
                        }
                    } else {
                        validMask[idx] = 0;
                    }
                }
            }
            for (int32_t k = 0; k < K; ++k) {
                for (int32_t hh = 0; hh < H_TILE; ++hh) {
                    int32_t idx = k * H_TILE + hh;
                    if (validMask[idx]) {
                        diff.SetValue(idx, lse.GetValue(idx) - maxLse[hh]);
                    } else {
                        diff.SetValue(idx, -80.0f);
                    }
                }
            }
            PipeBarrier<PIPE_ALL>();

            // Vector Exp over all K * H_TILE entries (no host cmath!)
            Exp(w, diff, K * H_TILE);
            PipeBarrier<PIPE_ALL>();

            // Sum valid weights per head and compute Vector Ln
            for (int32_t hh = 0; hh < H_TILE; ++hh) {
                float s = 0.0f;
                for (int32_t k = 0; k < K; ++k) {
                    int32_t idx = k * H_TILE + hh;
                    float wk = validMask[idx] ? w.GetValue(idx) : 0.0f;
                    s += wk;
                }
                sumW.SetValue(hh, allEmpty[hh] ? 1.0f : s);
            }
            PipeBarrier<PIPE_ALL>();

            Ln(lnZ, sumW, H_TILE);
            PipeBarrier<PIPE_ALL>();

            for (int32_t hh = 0; hh < curH; ++hh) {
                if (allEmpty[hh]) {
                    outLse.SetValue(hh, negInf);
                    for (int32_t k = 0; k < K; ++k) normW[k * H_TILE + hh] = 0.0f;
                } else {
                    float s = sumW.GetValue(hh);
                    float invS = 1.0f / s;
                    outLse.SetValue(hh, maxLse[hh] + lnZ.GetValue(hh));
                    for (int32_t k = 0; k < K; ++k) {
                        int32_t idx = k * H_TILE + hh;
                        normW[idx] = validMask[idx] ? (w.GetValue(idx) * invS) : 0.0f;
                    }
                }
            }
            PipeBarrier<PIPE_ALL>();

            // Write merged_lse[b, h0..h0+curH-1]
            DataCopyPad(mergedLseGm[b * H + h0], outLse, lseCopyParams);

            // Accumulate merged_out[b, h0..h0+curH-1, 0..D-1] with contiguous curH*D DMAs
            int32_t tileElems = curH * D;
            Duplicate(acc, 0.0f, tileElems);
            PipeBarrier<PIPE_V>();

            for (int32_t k = 0; k < K; ++k) {
                bool anyActive = false;
                for (int32_t hh = 0; hh < curH; ++hh) {
                    if (normW[k * H_TILE + hh] != 0.0f) { anyActive = true; break; }
                }
                if (!anyActive) continue;

                int64_t srcOff = ((b * K + k) * H + h0) * D;
                DataCopy(inBf, splitOutGm[srcOff], tileElems);
                PipeBarrier<PIPE_ALL>();
                Cast(inF, inBf, RoundMode::CAST_NONE, tileElems);
                PipeBarrier<PIPE_V>();

                for (int32_t hh = 0; hh < curH; ++hh) {
                    float wk = normW[k * H_TILE + hh];
                    if (wk != 0.0f) {
                        Axpy(acc[hh * D], inF[hh * D], wk, D);
                    }
                }
                PipeBarrier<PIPE_V>();
            }

            Cast(outBf, acc, RoundMode::CAST_RINT, tileElems);
            PipeBarrier<PIPE_ALL>();
            DataCopy(mergedOutGm[(b * H + h0) * D], outBf, tileElems);
            PipeBarrier<PIPE_ALL>();
        }
    }

private:
    TPipe pipe;
    TBuf<TPosition::VECCALC> lseBuf, diffBuf, wBuf, sumBuf, lnZBuf, outLseBuf;
    TBuf<TPosition::VECCALC> inBfBuf, inFBuf, accBuf, outBfBuf;
    GlobalTensor<bfloat16_t> splitOutGm, mergedOutGm;
    GlobalTensor<float> splitLseGm, mergedLseGm;
    int64_t B;
    int32_t K, H, D;
};

extern "C" __global__ __aicore__ void mla_merge_attn_states_kernel(
    GM_ADDR split_out, GM_ADDR split_lse,
    GM_ADDR merged_out, GM_ADDR merged_lse,
    int64_t B, int32_t K, int32_t H, int32_t D) {
    MlaMergeAttnStatesOracle op;
    op.Init(split_out, split_lse, merged_out, merged_lse, B, K, H, D);
    op.Process();
}

void launch_mla_merge_attn_states(
    uint32_t blockDim, void* stream,
    void* split_out, void* split_lse,
    void* merged_out, void* merged_lse,
    int64_t B, int32_t K, int32_t H, int32_t D) {
    mla_merge_attn_states_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(split_out), reinterpret_cast<uint8_t*>(split_lse),
        reinterpret_cast<uint8_t*>(merged_out), reinterpret_cast<uint8_t*>(merged_lse),
        B, K, H, D);
}
KERNEL_EOF

cat << 'BIND_EOF' > csrc/binding.cpp
#include <pybind11/pybind11.h>
#include <torch/extension.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include <cstdint>
#include <tuple>

void launch_mla_merge_attn_states(
    uint32_t blockDim, void* stream,
    void* split_out, void* split_lse,
    void* merged_out, void* merged_lse,
    int64_t B, int32_t K, int32_t H, int32_t D);

std::tuple<torch::Tensor, torch::Tensor> mla_merge_forward(
    torch::Tensor split_out, torch::Tensor split_lse) {
    TORCH_CHECK(split_out.dim() == 4, "split_out must be [B, K, H, D]");
    TORCH_CHECK(split_lse.dim() == 3, "split_lse must be [B, K, H]");
    TORCH_CHECK(split_out.scalar_type() == at::ScalarType::BFloat16, "split_out must be bfloat16");
    TORCH_CHECK(split_lse.scalar_type() == at::ScalarType::Float, "split_lse must be float32");
    split_out = split_out.contiguous();
    split_lse = split_lse.contiguous();

    int64_t B = split_out.size(0);
    int32_t K = static_cast<int32_t>(split_out.size(1));
    int32_t H = static_cast<int32_t>(split_out.size(2));
    int32_t D = static_cast<int32_t>(split_out.size(3));
    TORCH_CHECK(K >= 1 && K <= 16, "K_splits must be in 1..16");
    TORCH_CHECK(D > 0 && D <= 512 && (D % 16 == 0), "D must be multiple of 16 in 16..512");

    auto merged_out = torch::empty({B, H, D}, split_out.options());
    auto merged_lse = torch::empty({B, H}, split_lse.options());
    if (B == 0) return {merged_out, merged_lse};

    int64_t totalTasks = B * ((H + 7) / 8);
    uint32_t blockDim = static_cast<uint32_t>(totalTasks < 40 ? totalTasks : 40);
    auto stream = c10_npu::getCurrentNPUStream().stream();
    launch_mla_merge_attn_states(
        blockDim, stream,
        split_out.data_ptr(), split_lse.data_ptr(),
        merged_out.data_ptr(), merged_lse.data_ptr(),
        B, K, H, D);
    return {merged_out, merged_lse};
}

PYBIND11_MODULE(c2a_ext, m) {
    m.def("mla_merge_forward", &mla_merge_forward, "Ascend C MLA Merge Attn States");
}
BIND_EOF

cat << 'SOL_EOF' > solution.py
import torch
import torch_npu  # noqa: F401
import c2a_ext

def mla_merge_attn_states(
    split_out: torch.Tensor,
    split_lse: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    return c2a_ext.mla_merge_forward(split_out, split_lse)
SOL_EOF

bash build.sh
python3 dev_bench.py
