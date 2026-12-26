#!/usr/bin/env bash
set -euo pipefail
cd /workspace
mkdir -p csrc

cat << 'KERNEL_EOF' > csrc/kernel.cpp
#include "kernel_operator.h"
#include <cstdint>

using namespace AscendC;

constexpr int32_t MAX_N = 4096;
constexpr int32_t SMALL_CHUNK = 256; // handles s = 1, 2, 4, 8, 16, 32 via full 256-wide Gather SIMD

class FastWhtOracle {
public:
    __aicore__ inline FastWhtOracle() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR out, int64_t M, int32_t N, float scale) {
        this->M = M;
        this->N = N;
        this->scale = scale;
        xGm.SetGlobalBuffer((__gm__ bfloat16_t*)x, M * N);
        outGm.SetGlobalBuffer((__gm__ bfloat16_t*)out, M * N);

        pipe.InitBuffer(bfBuf, MAX_N * sizeof(bfloat16_t));
        pipe.InitBuffer(bufA, MAX_N * sizeof(float));
        pipe.InitBuffer(bufB, MAX_N * sizeof(float));
        pipe.InitBuffer(tmpBuf, SMALL_CHUNK * sizeof(float));
        pipe.InitBuffer(idxBuf, 6 * SMALL_CHUNK * sizeof(uint32_t));
        pipe.InitBuffer(signBuf, 6 * SMALL_CHUNK * sizeof(float));
    }

    __aicore__ inline void Process() {
        int64_t cid = GetBlockIdx();
        int64_t cnum = GetBlockNum();

        LocalTensor<bfloat16_t> bf = bfBuf.Get<bfloat16_t>();
        LocalTensor<float> a = bufA.Get<float>();
        LocalTensor<float> b = bufB.Get<float>();
        LocalTensor<float> tmp = tmpBuf.Get<float>();
        LocalTensor<uint32_t> partnerIdx = idxBuf.Get<uint32_t>();
        LocalTensor<float> signVec = signBuf.Get<float>();

        // Precompute Gather byte-offsets & butterfly signs for strides 1, 2, 4, 8, 16, 32
        for (int32_t sIdx = 0; sIdx < 6; ++sIdx) {
            int32_t s = 1 << sIdx;
            int32_t base = sIdx * SMALL_CHUNK;
            for (int32_t i = 0; i < SMALL_CHUNK; ++i) {
                partnerIdx.SetValue(base + i, static_cast<uint32_t>((i ^ s) * 4));
                signVec.SetValue(base + i, ((i & s) == 0) ? 1.0f : -1.0f);
            }
        }
        PipeBarrier<PIPE_ALL>();

        for (int64_t m = cid; m < M; m += cnum) {
            DataCopy(bf, xGm[m * N], N);
            PipeBarrier<PIPE_ALL>();
            Cast(a, bf, RoundMode::CAST_NONE, N);
            PipeBarrier<PIPE_V>();

            bool curIsA = true;

            // Stages s = 1, 2, 4, 8, 16, 32 using 256-wide Vector Gather + Mul + Add
            for (int32_t sIdx = 0; sIdx < 6; ++sIdx) {
                LocalTensor<float> cur = curIsA ? a : b;
                LocalTensor<float> nxt = curIsA ? b : a;
                int32_t base = sIdx * SMALL_CHUNK;
                for (int32_t off = 0; off < N; off += SMALL_CHUNK) {
                    Gather(tmp, cur[off], partnerIdx[base], 0u, static_cast<uint32_t>(SMALL_CHUNK));
                    PipeBarrier<PIPE_V>();
                    Mul(nxt[off], cur[off], signVec[base], SMALL_CHUNK);
                    PipeBarrier<PIPE_V>();
                    Add(nxt[off], nxt[off], tmp, SMALL_CHUNK);
                    PipeBarrier<PIPE_V>();
                }
                curIsA = !curIsA;
            }

            // Stages s = 64, 128, ..., N/2 using pure contiguous 256B-aligned Vector Add/Sub
            for (int32_t s = 64; s < N; s <<= 1) {
                LocalTensor<float> cur = curIsA ? a : b;
                LocalTensor<float> nxt = curIsA ? b : a;
                for (int32_t blk = 0; blk < N; blk += (s << 1)) {
                    Add(nxt[blk], cur[blk], cur[blk + s], s);
                    Sub(nxt[blk + s], cur[blk], cur[blk + s], s);
                }
                PipeBarrier<PIPE_V>();
                curIsA = !curIsA;
            }

            LocalTensor<float> res = curIsA ? a : b;
            Muls(res, res, scale, N);
            PipeBarrier<PIPE_V>();
            Cast(bf, res, RoundMode::CAST_RINT, N);
            PipeBarrier<PIPE_ALL>();
            DataCopy(outGm[m * N], bf, N);
            PipeBarrier<PIPE_ALL>();
        }
    }

private:
    TPipe pipe;
    TBuf<TPosition::VECCALC> bfBuf, bufA, bufB, tmpBuf, idxBuf, signBuf;
    GlobalTensor<bfloat16_t> xGm, outGm;
    int64_t M;
    int32_t N;
    float scale;
};

extern "C" __global__ __aicore__ void fast_wht_kernel(
    GM_ADDR x, GM_ADDR out, int64_t M, int32_t N, float scale) {
    FastWhtOracle op;
    op.Init(x, out, M, N, scale);
    op.Process();
}

void launch_fast_wht(uint32_t blockDim, void* stream,
                     void* x, void* out, int64_t M, int32_t N, float scale) {
    fast_wht_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(x), reinterpret_cast<uint8_t*>(out),
        M, N, scale);
}
KERNEL_EOF

cat << 'BIND_EOF' > csrc/binding.cpp
#include <pybind11/pybind11.h>
#include <torch/extension.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include <cmath>
#include <cstdint>

void launch_fast_wht(uint32_t blockDim, void* stream,
                     void* x, void* out, int64_t M, int32_t N, float scale);

torch::Tensor fast_wht_forward(torch::Tensor x, c10::optional<double> scale_opt) {
    TORCH_CHECK(x.dim() == 2, "x must be 2D [M, N]");
    TORCH_CHECK(x.scalar_type() == at::ScalarType::BFloat16, "x must be bfloat16");
    x = x.contiguous();
    int64_t M = x.size(0);
    int32_t N = static_cast<int32_t>(x.size(1));
    TORCH_CHECK(N >= 256 && N <= 4096 && (N & (N - 1)) == 0, "N must be power of 2 in [256, 4096]");
    auto out = torch::empty_like(x);
    if (M == 0) return out;
    float scale = scale_opt.has_value()
        ? static_cast<float>(scale_opt.value())
        : static_cast<float>(1.0 / std::sqrt(static_cast<double>(N)));
    uint32_t blockDim = static_cast<uint32_t>(M < 40 ? M : 40);
    auto stream = c10_npu::getCurrentNPUStream().stream();
    launch_fast_wht(blockDim, stream, x.data_ptr(), out.data_ptr(), M, N, scale);
    return out;
}

PYBIND11_MODULE(c2a_ext, m) {
    m.def("fast_wht_forward", &fast_wht_forward, "Ascend C Fast Walsh-Hadamard Transform");
}
BIND_EOF

cat << 'SOL_EOF' > solution.py
import torch
import torch_npu  # noqa: F401
import c2a_ext

def fast_walsh_hadamard_transform(x: torch.Tensor, scale: float | None = None) -> torch.Tensor:
    return c2a_ext.fast_wht_forward(x, scale)
SOL_EOF

bash build.sh
python3 dev_bench.py
