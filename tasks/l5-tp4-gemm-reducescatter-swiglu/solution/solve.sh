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

constexpr int32_t TILE = 512;

class FusedAddRmsNormOracle {
public:
    __aicore__ inline void Init(
        GM_ADDR rs_in, GM_ADDR res_shard, GM_ADDR gamma,
        GM_ADDR norm_shard, GM_ADDR upd_res_shard,
        int64_t M_shard, int64_t N, float eps) {
        rsGm.SetGlobalBuffer((__gm__ bfloat16_t*)rs_in, M_shard * N);
        resGm.SetGlobalBuffer((__gm__ bfloat16_t*)res_shard, M_shard * N);
        gammaGm.SetGlobalBuffer((__gm__ bfloat16_t*)gamma, N);
        normGm.SetGlobalBuffer((__gm__ bfloat16_t*)norm_shard, M_shard * N);
        updGm.SetGlobalBuffer((__gm__ bfloat16_t*)upd_res_shard, M_shard * N);
        this->M_shard = M_shard;
        this->N = N;
        this->eps = eps;

        pipe.InitBuffer(b0Buf, TILE * sizeof(bfloat16_t));
        pipe.InitBuffer(b1Buf, TILE * sizeof(bfloat16_t));
        pipe.InitBuffer(b2Buf, TILE * sizeof(bfloat16_t));
        pipe.InitBuffer(f0Buf, TILE * sizeof(float));
        pipe.InitBuffer(f1Buf, TILE * sizeof(float));
        pipe.InitBuffer(f2Buf, TILE * sizeof(float));
        pipe.InitBuffer(workBuf, TILE * sizeof(float));
    }

    __aicore__ inline void Process() {
        int64_t cid = GetBlockIdx();
        int64_t cnum = GetBlockNum();
        LocalTensor<bfloat16_t> b0 = b0Buf.Get<bfloat16_t>();
        LocalTensor<bfloat16_t> b1 = b1Buf.Get<bfloat16_t>();
        LocalTensor<bfloat16_t> b2 = b2Buf.Get<bfloat16_t>();
        LocalTensor<float> f0 = f0Buf.Get<float>();
        LocalTensor<float> f1 = f1Buf.Get<float>();
        LocalTensor<float> f2 = f2Buf.Get<float>();
        LocalTensor<float> work = workBuf.Get<float>();

        for (int64_t m = cid; m < M_shard; m += cnum) {
            int64_t base = m * N;
            float sq = 0.0f;
            for (int64_t off = 0; off < N; off += TILE) {
                int64_t cur = N - off;
                if (cur > TILE) cur = TILE;
                DataCopy(b0, rsGm[base + off], cur);
                DataCopy(b1, resGm[base + off], cur);
                PipeBarrier<PIPE_ALL>();
                Cast(f0, b0, RoundMode::CAST_NONE, cur);
                Cast(f1, b1, RoundMode::CAST_NONE, cur);
                PipeBarrier<PIPE_V>();
                Add(f0, f0, f1, cur);
                PipeBarrier<PIPE_V>();
                Cast(b2, f0, RoundMode::CAST_RINT, cur);
                Mul(f1, f0, f0, cur);
                PipeBarrier<PIPE_ALL>();
                DataCopy(updGm[base + off], b2, cur);
                ReduceSum<float>(f0, f1, work, cur);
                PipeBarrier<PIPE_ALL>();
                sq += f0.GetValue(0);
                PipeBarrier<PIPE_ALL>();
            }
            float ms = sq / static_cast<float>(N) + eps;
            Duplicate(f0, ms, 8);
            PipeBarrier<PIPE_V>();
            Rsqrt(f1, f0, 8);
            PipeBarrier<PIPE_ALL>();
            float rsig = f1.GetValue(0);
            rsig = rsig * (1.5f - 0.5f * ms * rsig * rsig);

            for (int64_t off = 0; off < N; off += TILE) {
                int64_t cur = N - off;
                if (cur > TILE) cur = TILE;
                DataCopy(b0, rsGm[base + off], cur);
                DataCopy(b1, resGm[base + off], cur);
                DataCopy(b2, gammaGm[off], cur);
                PipeBarrier<PIPE_ALL>();
                Cast(f0, b0, RoundMode::CAST_NONE, cur);
                Cast(f1, b1, RoundMode::CAST_NONE, cur);
                Cast(f2, b2, RoundMode::CAST_NONE, cur);
                PipeBarrier<PIPE_V>();
                Add(f0, f0, f1, cur);
                PipeBarrier<PIPE_V>();
                Muls(f0, f0, rsig, cur);
                PipeBarrier<PIPE_V>();
                Mul(f0, f0, f2, cur);
                PipeBarrier<PIPE_V>();
                Cast(b0, f0, RoundMode::CAST_RINT, cur);
                PipeBarrier<PIPE_ALL>();
                DataCopy(normGm[base + off], b0, cur);
                PipeBarrier<PIPE_ALL>();
            }
        }
    }
private:
    TPipe pipe;
    TBuf<TPosition::VECCALC> b0Buf, b1Buf, b2Buf, f0Buf, f1Buf, f2Buf, workBuf;
    GlobalTensor<bfloat16_t> rsGm, resGm, gammaGm, normGm, updGm;
    int64_t M_shard, N;
    float eps;
};

extern "C" __global__ __aicore__ void fused_add_rmsnorm_kernel(
    GM_ADDR rs_in, GM_ADDR res_shard, GM_ADDR gamma,
    GM_ADDR norm_shard, GM_ADDR upd_res_shard,
    int64_t M_shard, int64_t N, float eps) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    FusedAddRmsNormOracle op;
    op.Init(rs_in, res_shard, gamma, norm_shard, upd_res_shard, M_shard, N, eps);
    op.Process();
}

void launch_fused_add_rmsnorm(uint32_t blockDim, void* stream,
                              void* rs_in, void* res_shard, void* gamma,
                              void* norm_shard, void* upd_res_shard,
                              int64_t M_shard, int64_t N, float eps) {
    fused_add_rmsnorm_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(rs_in), reinterpret_cast<uint8_t*>(res_shard),
        reinterpret_cast<uint8_t*>(gamma), reinterpret_cast<uint8_t*>(norm_shard),
        reinterpret_cast<uint8_t*>(upd_res_shard), M_shard, N, eps);
}
VEC_EOF

cat << 'BIND_EOF' > csrc/binding.cpp
#include <pybind11/pybind11.h>
#include <torch/extension.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "lib/matmul/matmul_tiling.h"
#include <algorithm>
#include <cstdint>
#include <tuple>
#include <unordered_map>

void launch_cube_linear(uint32_t blockDim, void* stream,
                        void* a, void* b, void* c,
                        int32_t M, int32_t N, int32_t K, int32_t tileM, int32_t tileN,
                        TCubeTiling* tiling);
void launch_fused_add_rmsnorm(uint32_t blockDim, void* stream,
                              void* rs_in, void* res_shard, void* gamma,
                              void* norm_shard, void* upd_res_shard,
                              int64_t M_shard, int64_t N, float eps);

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

std::tuple<torch::Tensor, torch::Tensor> fused_add_rmsnorm_op(
    torch::Tensor rs_in, torch::Tensor res_shard, torch::Tensor gamma, double eps) {
    int64_t M_shard = rs_in.size(0);
    int64_t N = rs_in.size(1);
    auto norm_shard = torch::empty({M_shard, N}, rs_in.options());
    auto upd_res_shard = torch::empty({M_shard, N}, rs_in.options());
    if (M_shard == 0) return {norm_shard, upd_res_shard};
    auto stream = c10_npu::getCurrentNPUStream().stream();
    uint32_t blockDim = static_cast<uint32_t>(std::min<int64_t>(M_shard, 40));
    launch_fused_add_rmsnorm(blockDim, stream,
                             rs_in.data_ptr(), res_shard.data_ptr(), gamma.data_ptr(),
                             norm_shard.data_ptr(), upd_res_shard.data_ptr(),
                             M_shard, N, static_cast<float>(eps));
    return {norm_shard, upd_res_shard};
}

PYBIND11_MODULE(c2a_ext, m) {
    m.def("cube_linear", &cube_linear_op, "Ascend C Cube Linear BF16");
    m.def("fused_add_rmsnorm", &fused_add_rmsnorm_op, "Ascend C Fused Residual Add + RMSNorm");
}
BIND_EOF

cat << 'SOL_EOF' > solution.py
import torch
import torch_npu  # noqa: F401
import torch.distributed as dist
import c2a_ext

def tp4_gemm_reducescatter_rms(
    x_local: torch.Tensor,
    w_local: torch.Tensor,
    res_shard: torch.Tensor,
    gamma: torch.Tensor,
    eps: float = 1e-6,
    group=None,
) -> tuple[torch.Tensor, torch.Tensor]:
    world = dist.get_world_size(group)
    M = x_local.size(0)
    N = w_local.size(0)
    if M == 0:
        return (
            torch.empty((0, N), dtype=x_local.dtype, device=x_local.device),
            torch.empty((0, N), dtype=x_local.dtype, device=x_local.device),
        )
    partial = c2a_ext.cube_linear(x_local, w_local)
    scattered = torch.empty((M // world, N), dtype=x_local.dtype, device=x_local.device)
    dist.reduce_scatter_tensor(scattered, partial, group=group)
    return c2a_ext.fused_add_rmsnorm(scattered, res_shard, gamma, float(eps))
SOL_EOF

bash build.sh
