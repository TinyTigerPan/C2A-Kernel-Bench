#!/usr/bin/env bash
set -euo pipefail
cd /workspace

cat << 'MATMUL_EOF' > csrc/matmul_kernel.cpp
#define ASCENDC_CUBE_ONLY
#include "kernel_operator.h"
#include "lib/matmul_intf.h"
#include <cstdint>

using namespace AscendC;

class CubeLinearOracle {
public:
    __aicore__ inline CubeLinearOracle() {}

    __aicore__ inline void Init(GM_ADDR a, GM_ADDR b, GM_ADDR c,
                                int32_t M, int32_t N, int32_t K,
                                int32_t tileM, int32_t tileN,
                                const TCubeTiling& tiling) {
        this->M = M;
        this->N = N;
        this->K = K;
        this->tileM = tileM;
        this->tileN = tileN;
        aGm.SetGlobalBuffer((__gm__ bfloat16_t*)a, (int64_t)M * K);
        bGm.SetGlobalBuffer((__gm__ bfloat16_t*)b, (int64_t)N * K);
        cGm.SetGlobalBuffer((__gm__ bfloat16_t*)c, (int64_t)M * N);
        mm.Init(&tiling, &pipe);
    }

    __aicore__ inline void Process() {
        int32_t mTiles = (M + tileM - 1) / tileM;
        int32_t nTiles = (N + tileN - 1) / tileN;
        int32_t totalTiles = mTiles * nTiles;
        int32_t cid = GetBlockIdx();
        int32_t cnum = GetBlockNum();

        for (int32_t t = cid; t < totalTiles; t += cnum) {
            int32_t mt = t / nTiles;
            int32_t nt = t % nTiles;
            int32_t mOff = mt * tileM;
            int32_t nOff = nt * tileN;
            int32_t curM = (M - mOff) < tileM ? (M - mOff) : tileM;
            int32_t curN = (N - nOff) < tileN ? (N - nOff) : tileN;

            mm.SetTail(curM, curN, K);
            mm.SetTensorA(aGm[(int64_t)mOff * K], false);
            mm.SetTensorB(bGm[(int64_t)nOff * K], true);
            mm.IterateAll(cGm[(int64_t)mOff * N + nOff]);
            mm.End();
        }
    }

    using AType = matmul::MatmulType<TPosition::GM, CubeFormat::ND, bfloat16_t, false>;
    using BType = matmul::MatmulType<TPosition::GM, CubeFormat::ND, bfloat16_t, true>;
    using CType = matmul::MatmulType<TPosition::GM, CubeFormat::ND, bfloat16_t>;
    using BiasType = matmul::MatmulType<TPosition::GM, CubeFormat::ND, float>;
    matmul::Matmul<AType, BType, CType, BiasType> mm;
    TPipe pipe;
private:
    GlobalTensor<bfloat16_t> aGm, bGm, cGm;
    int32_t M, N, K, tileM, tileN;
};

extern "C" __global__ __aicore__ void cube_linear_kernel(
    GM_ADDR a, GM_ADDR b, GM_ADDR c,
    int32_t M, int32_t N, int32_t K, int32_t tileM, int32_t tileN,
    TCubeTiling tiling) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    CubeLinearOracle op;
    op.Init(a, b, c, M, N, K, tileM, tileN, tiling);
    op.Process();
}

void launch_cube_linear(uint32_t blockDim, void* stream,
                        void* a, void* b, void* c,
                        int32_t M, int32_t N, int32_t K, int32_t tileM, int32_t tileN,
                        TCubeTiling* tiling) {
    cube_linear_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(a), reinterpret_cast<uint8_t*>(b),
        reinterpret_cast<uint8_t*>(c), M, N, K, tileM, tileN, tiling);
}
MATMUL_EOF

cat << 'VEC_EOF' > csrc/vec_kernel.cpp
#include "kernel_operator.h"
#include <cstdint>

using namespace AscendC;

constexpr int32_t TILE = 1024;

class FusedSwiGluOracle {
public:
    __aicore__ inline void Init(GM_ADDR gate, GM_ADDR up, GM_ADDR out, int64_t total_elems) {
        gateGm.SetGlobalBuffer((__gm__ bfloat16_t*)gate, total_elems);
        upGm.SetGlobalBuffer((__gm__ bfloat16_t*)up, total_elems);
        outGm.SetGlobalBuffer((__gm__ bfloat16_t*)out, total_elems);
        this->totalElems = total_elems;

        pipe.InitBuffer(bgBuf, TILE * sizeof(bfloat16_t));
        pipe.InitBuffer(buBuf, TILE * sizeof(bfloat16_t));
        pipe.InitBuffer(fgBuf, TILE * sizeof(float));
        pipe.InitBuffer(fuBuf, TILE * sizeof(float));
        pipe.InitBuffer(tmpBuf, TILE * sizeof(float));
    }

    __aicore__ inline void Process() {
        int64_t cid = GetBlockIdx();
        int64_t cnum = GetBlockNum();
        int64_t totalTiles = (totalElems + TILE - 1) / TILE;

        LocalTensor<bfloat16_t> bg = bgBuf.Get<bfloat16_t>();
        LocalTensor<bfloat16_t> bu = buBuf.Get<bfloat16_t>();
        LocalTensor<float> fg = fgBuf.Get<float>();
        LocalTensor<float> fu = fuBuf.Get<float>();
        LocalTensor<float> tmp = tmpBuf.Get<float>();

        for (int64_t t = cid; t < totalTiles; t += cnum) {
            int64_t off = t * TILE;
            int64_t cur = totalElems - off;
            if (cur > TILE) cur = TILE;
            int32_t alignCur = static_cast<int32_t>(((cur + 15) / 16) * 16);

            if ((cur & 15) == 0) {
                DataCopy(bg, gateGm[off], static_cast<int32_t>(cur));
                DataCopy(bu, upGm[off], static_cast<int32_t>(cur));
            } else {
                DataCopyExtParams cp{1, static_cast<uint32_t>(cur * sizeof(bfloat16_t)), 0, 0, 0};
                DataCopyPadExtParams<bfloat16_t> pp{false, 0, 0, static_cast<bfloat16_t>(0)};
                DataCopyPad(bg, gateGm[off], cp, pp);
                DataCopyPad(bu, upGm[off], cp, pp);
            }
            PipeBarrier<PIPE_ALL>();

            Cast(fg, bg, RoundMode::CAST_NONE, alignCur);
            Cast(fu, bu, RoundMode::CAST_NONE, alignCur);
            PipeBarrier<PIPE_V>();

            Muls(tmp, fg, -1.0f, alignCur);
            PipeBarrier<PIPE_V>();
            Exp(tmp, tmp, alignCur);
            PipeBarrier<PIPE_V>();
            Adds(tmp, tmp, 1.0f, alignCur);
            PipeBarrier<PIPE_V>();
            Div(fg, fg, tmp, alignCur);
            PipeBarrier<PIPE_V>();
            Mul(fg, fg, fu, alignCur);
            PipeBarrier<PIPE_V>();

            Cast(bg, fg, RoundMode::CAST_RINT, alignCur);
            PipeBarrier<PIPE_ALL>();

            if ((cur & 15) == 0) {
                DataCopy(outGm[off], bg, static_cast<int32_t>(cur));
            } else {
                DataCopyExtParams cp{1, static_cast<uint32_t>(cur * sizeof(bfloat16_t)), 0, 0, 0};
                DataCopyPad(outGm[off], bg, cp);
            }
            PipeBarrier<PIPE_ALL>();
        }
    }
private:
    TPipe pipe;
    TBuf<TPosition::VECCALC> bgBuf, buBuf, fgBuf, fuBuf, tmpBuf;
    GlobalTensor<bfloat16_t> gateGm, upGm, outGm;
    int64_t totalElems;
};

extern "C" __global__ __aicore__ void fused_swiglu_kernel(
    GM_ADDR gate, GM_ADDR up, GM_ADDR out, int64_t total_elems) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    FusedSwiGluOracle op;
    op.Init(gate, up, out, total_elems);
    op.Process();
}

void launch_fused_swiglu(uint32_t blockDim, void* stream,
                         void* gate, void* up, void* out, int64_t total_elems) {
    fused_swiglu_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(gate), reinterpret_cast<uint8_t*>(up),
        reinterpret_cast<uint8_t*>(out), total_elems);
}
VEC_EOF

cat << 'BIND_EOF' > csrc/binding.cpp
#include <pybind11/pybind11.h>
#include <torch/extension.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "lib/matmul/matmul_tiling.h"
#include <cstdint>
#include <unordered_map>

void launch_cube_linear(uint32_t blockDim, void* stream,
                        void* a, void* b, void* c,
                        int32_t M, int32_t N, int32_t K, int32_t tileM, int32_t tileN,
                        TCubeTiling* tiling);
void launch_fused_swiglu(uint32_t blockDim, void* stream,
                         void* gate, void* up, void* out, int64_t total_elems);

namespace {
struct TilingKey {
    int32_t M, N, K;
    bool operator==(const TilingKey& o) const { return M == o.M && N == o.N && K == o.K; }
};
struct TilingKeyHash {
    size_t operator()(const TilingKey& k) const {
        return ((size_t)k.M * 1000003ULL) ^ ((size_t)k.N * 10007ULL) ^ (size_t)k.K;
    }
};
struct CachedTiling {
    TCubeTiling tiling;
    int32_t tileM, tileN;
    uint32_t blockDim;
};
std::unordered_map<TilingKey, CachedTiling, TilingKeyHash> g_tiling_cache;
} // namespace

torch::Tensor cube_linear_op(torch::Tensor x, torch::Tensor w) {
    int32_t M = static_cast<int32_t>(x.size(0));
    int32_t K = static_cast<int32_t>(x.size(1));
    int32_t N = static_cast<int32_t>(w.size(0));
    auto out = torch::empty({M, N}, x.options());
    if (M == 0) return out;

    TilingKey key{M, N, K};
    auto it = g_tiling_cache.find(key);
    if (it == g_tiling_cache.end()) {
        int32_t tileM = std::min<int32_t>(M, 128);
        int32_t tileN = std::min<int32_t>(N, 256);
        auto ascendcPlatform = platform_ascendc::PlatformAscendCManager::GetInstance("Ascend910B3");
        matmul_tiling::MatmulApiTiling mmTiling(*ascendcPlatform);
        mmTiling.SetAType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, matmul_tiling::DataType::DT_BF16, false);
        mmTiling.SetBType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, matmul_tiling::DataType::DT_BF16, true);
        mmTiling.SetCType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, matmul_tiling::DataType::DT_BF16);
        mmTiling.SetBias(false);
        mmTiling.SetOrgShape(M, N, K);
        mmTiling.SetShape(tileM, tileN, K);
        mmTiling.SetBufferSpace(-1, -1, -1);
        CachedTiling ct{};
        int64_t ret = mmTiling.GetTiling(ct.tiling);
        TORCH_CHECK(ret != -1, "MatmulApiTiling GetTiling failed");
        ct.tileM = tileM;
        ct.tileN = tileN;
        int32_t totalTiles = ((M + tileM - 1) / tileM) * ((N + tileN - 1) / tileN);
        ct.blockDim = static_cast<uint32_t>(std::min<int32_t>(totalTiles, 20));
        it = g_tiling_cache.emplace(key, ct).first;
    }

    auto stream = c10_npu::getCurrentNPUStream().stream();
    launch_cube_linear(it->second.blockDim, stream,
                       x.data_ptr(), w.data_ptr(), out.data_ptr(),
                       M, N, K, it->second.tileM, it->second.tileN, &it->second.tiling);
    return out;
}

torch::Tensor fused_swiglu_op(torch::Tensor gate, torch::Tensor up) {
    int64_t total_elems = gate.numel();
    auto out = torch::empty_like(gate);
    if (total_elems == 0) return out;
    auto stream = c10_npu::getCurrentNPUStream().stream();
    int64_t tiles = (total_elems + 1023) / 1024;
    uint32_t blockDim = static_cast<uint32_t>(std::min<int64_t>(tiles, 40));
    launch_fused_swiglu(blockDim, stream, gate.data_ptr(), up.data_ptr(), out.data_ptr(), total_elems);
    return out;
}

PYBIND11_MODULE(c2a_ext, m) {
    m.def("cube_linear", &cube_linear_op, "Ascend C Cube Linear BF16");
    m.def("fused_swiglu", &fused_swiglu_op, "Ascend C Fused SwiGLU");
}
BIND_EOF

cat << 'SOL_EOF' > solution.py
import torch
import torch_npu  # noqa: F401
import torch.distributed as dist
import c2a_ext

def tp4_allgather_gemm_swiglu(
    x_shard: torch.Tensor,
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    group=None,
) -> torch.Tensor:
    M_local = x_shard.size(0)
    K = x_shard.size(1)
    N_local = w_gate.size(0)
    if M_local == 0:
        return torch.empty((0, N_local), dtype=x_shard.dtype, device=x_shard.device)
    world = dist.get_world_size(group)
    x_full = torch.empty((world * M_local, K), dtype=x_shard.dtype, device=x_shard.device)
    dist.all_gather_into_tensor(x_full, x_shard, group=group)
    gate = c2a_ext.cube_linear(x_full, w_gate)
    up = c2a_ext.cube_linear(x_full, w_up)
    return c2a_ext.fused_swiglu(gate, up)
SOL_EOF

bash build.sh
