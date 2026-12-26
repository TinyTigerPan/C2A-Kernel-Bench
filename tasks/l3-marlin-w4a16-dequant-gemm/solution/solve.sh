#!/usr/bin/env bash
set -euo pipefail
cd /workspace
mkdir -p csrc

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

cat << 'DEQ_EOF' > csrc/dequant_kernel.cpp
#include "kernel_operator.h"
#include <cstdint>

using namespace AscendC;

constexpr int32_t MAX_G = 8;          // 8 groups of 128 = 1024 weights (512 packed bytes)
constexpr int32_t MAX_B = MAX_G * 64; // 512 bytes
constexpr int32_t MAX_W = MAX_G * 128;// 1024 floats

class W4DequantG128Oracle {
public:
    __aicore__ inline W4DequantG128Oracle() {}

    __aicore__ inline void Init(GM_ADDR w_q4, GM_ADDR scales, GM_ADDR w_deq, int32_t N, int32_t K) {
        this->N = N;
        this->K = K;
        this->numG = K / 128;
        wQ4Gm.SetGlobalBuffer((__gm__ uint8_t*)w_q4, (int64_t)N * (K / 2));
        scGm.SetGlobalBuffer((__gm__ bfloat16_t*)scales, (int64_t)N * numG);
        wDeqGm.SetGlobalBuffer((__gm__ bfloat16_t*)w_deq, (int64_t)N * K);

        pipe.InitBuffer(loLutBuf, 256 * sizeof(float));
        pipe.InitBuffer(hiLutBuf, 256 * sizeof(float));
        pipe.InitBuffer(interIdxBuf, MAX_W * sizeof(uint32_t));
        pipe.InitBuffer(wU8Buf, MAX_B * sizeof(uint8_t));
        pipe.InitBuffer(wHalfBuf, MAX_B * sizeof(half));
        pipe.InitBuffer(wOffBuf, MAX_B * sizeof(int32_t));
        pipe.InitBuffer(pairFBuf, MAX_W * sizeof(float)); // [0..MAX_B-1]=lo, [MAX_B..MAX_W-1]=hi
        pipe.InitBuffer(deqFBuf, MAX_W * sizeof(float));
        pipe.InitBuffer(outBfBuf, MAX_W * sizeof(bfloat16_t));
        pipe.InitBuffer(scBfBuf, 16 * sizeof(bfloat16_t));
        pipe.InitBuffer(scFBuf, 16 * sizeof(float));
    }

    __aicore__ inline void Process() {
        int32_t cid = GetBlockIdx();
        int32_t cnum = GetBlockNum();

        LocalTensor<float> loLut = loLutBuf.Get<float>();
        LocalTensor<float> hiLut = hiLutBuf.Get<float>();
        LocalTensor<uint32_t> interIdx = interIdxBuf.Get<uint32_t>();
        LocalTensor<uint8_t> wU8 = wU8Buf.Get<uint8_t>();
        LocalTensor<half> wHalf = wHalfBuf.Get<half>();
        LocalTensor<int32_t> wI32 = wOffBuf.Get<int32_t>();
        LocalTensor<uint32_t> wU32 = wOffBuf.Get<uint32_t>();
        LocalTensor<float> pairF = pairFBuf.Get<float>();
        LocalTensor<float> deqF = deqFBuf.Get<float>();
        LocalTensor<bfloat16_t> outBf = outBfBuf.Get<bfloat16_t>();
        LocalTensor<bfloat16_t> scBf = scBfBuf.Get<bfloat16_t>();
        LocalTensor<float> scF = scFBuf.Get<float>();

        for (int32_t b = 0; b < 256; ++b) {
            loLut.SetValue(b, static_cast<float>((b & 0xF) - 8));
            hiLut.SetValue(b, static_cast<float>(((b >> 4) & 0xF) - 8));
        }
        for (int32_t j = 0; j < MAX_B; ++j) {
            interIdx.SetValue(2 * j, static_cast<uint32_t>(j * 4));
            interIdx.SetValue(2 * j + 1, static_cast<uint32_t>((MAX_B + j) * 4));
        }
        PipeBarrier<PIPE_ALL>();

        int32_t gTiles = (numG + MAX_G - 1) / MAX_G;
        int64_t totalTasks = (int64_t)N * gTiles;

        for (int64_t tid = cid; tid < totalTasks; tid += cnum) {
            int32_t n = static_cast<int32_t>(tid / gTiles);
            int32_t gt = static_cast<int32_t>(tid % gTiles);
            int32_t g0 = gt * MAX_G;
            int32_t curG = (numG - g0) < MAX_G ? (numG - g0) : MAX_G;
            int32_t curB = curG * 64;
            int32_t curW = curG * 128;

            DataCopy(wU8, wQ4Gm[(int64_t)n * (K / 2) + g0 * 64], curB);
            DataCopyExtParams scParams{1, static_cast<uint32_t>(curG * sizeof(bfloat16_t)), 0, 0, 0};
            DataCopyPadExtParams<bfloat16_t> scPad{false, 0, 0, 0};
            DataCopyPad(scBf, scGm[(int64_t)n * numG + g0], scParams, scPad);
            PipeBarrier<PIPE_ALL>();

            Cast(scF, scBf, RoundMode::CAST_NONE, 16);
            Cast(wHalf, wU8, RoundMode::CAST_NONE, curB);
            PipeBarrier<PIPE_V>();
            Cast(wI32, wHalf, RoundMode::CAST_RINT, curB);
            PipeBarrier<PIPE_V>();
            ShiftLeft(wI32, wI32, 2, curB);
            PipeBarrier<PIPE_V>();

            Gather(pairF, loLut, wU32, 0u, static_cast<uint32_t>(curB));
            Gather(pairF[MAX_B], hiLut, wU32, 0u, static_cast<uint32_t>(curB));
            PipeBarrier<PIPE_V>();

            Gather(deqF, pairF, interIdx, 0u, static_cast<uint32_t>(curW));
            PipeBarrier<PIPE_ALL>();

            for (int32_t g = 0; g < curG; ++g) {
                Muls(deqF[g * 128], deqF[g * 128], scF.GetValue(g), 128);
            }
            PipeBarrier<PIPE_V>();

            Cast(outBf, deqF, RoundMode::CAST_RINT, curW);
            PipeBarrier<PIPE_ALL>();
            DataCopy(wDeqGm[(int64_t)n * K + g0 * 128], outBf, curW);
            PipeBarrier<PIPE_ALL>();
        }
    }

private:
    TPipe pipe;
    TBuf<TPosition::VECCALC> loLutBuf, hiLutBuf, interIdxBuf;
    TBuf<TPosition::VECCALC> wU8Buf, wHalfBuf, wOffBuf, pairFBuf, deqFBuf, outBfBuf, scBfBuf, scFBuf;
    GlobalTensor<uint8_t> wQ4Gm;
    GlobalTensor<bfloat16_t> scGm, wDeqGm;
    int32_t N, K, numG;
};

extern "C" __global__ __aicore__ void w4_dequant_g128_kernel(
    GM_ADDR w_q4, GM_ADDR scales, GM_ADDR w_deq, int32_t N, int32_t K) {
    W4DequantG128Oracle op;
    op.Init(w_q4, scales, w_deq, N, K);
    op.Process();
}

void launch_w4_dequant_g128(uint32_t blockDim, void* stream,
                            void* w_q4, void* scales, void* w_deq,
                            int32_t N, int32_t K) {
    w4_dequant_g128_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(w_q4), reinterpret_cast<uint8_t*>(scales),
        reinterpret_cast<uint8_t*>(w_deq), N, K);
}
DEQ_EOF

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
void launch_w4_dequant_g128(uint32_t blockDim, void* stream,
                            void* w_q4, void* scales, void* w_deq,
                            int32_t N, int32_t K);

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

torch::Tensor marlin_w4a16_forward(torch::Tensor x, torch::Tensor w_q4, torch::Tensor scales) {
    TORCH_CHECK(x.dim() == 2 && w_q4.dim() == 2 && scales.dim() == 2, "invalid dims: expected 2D x, w_q4, scales");
    TORCH_CHECK(x.scalar_type() == at::ScalarType::BFloat16, "x must be bfloat16");
    TORCH_CHECK(w_q4.scalar_type() == at::ScalarType::Byte, "w_q4 must be uint8");
    TORCH_CHECK(scales.scalar_type() == at::ScalarType::BFloat16, "scales must be bfloat16");
    x = x.contiguous();
    w_q4 = w_q4.contiguous();
    scales = scales.contiguous();
    int32_t M = static_cast<int32_t>(x.size(0));
    int32_t K = static_cast<int32_t>(x.size(1));
    int32_t N = static_cast<int32_t>(w_q4.size(0));
    TORCH_CHECK(K > 0 && (K % 128) == 0 && w_q4.size(1) == K / 2 &&
                scales.size(0) == N && scales.size(1) == K / 128, "invalid shapes");

    auto out = torch::empty({M, N}, x.options());
    if (M == 0 || N == 0) return out;

    auto w_deq = torch::empty({N, K}, x.options());
    auto stream = c10_npu::getCurrentNPUStream().stream();

    // Stage 1: Vector W4 Group-128 Dequant -> BF16
    int64_t gTiles = ((K / 128) + 7) / 8;
    int64_t totalD = (int64_t)N * gTiles;
    uint32_t deqBlocks = static_cast<uint32_t>(totalD < 40 ? totalD : 40);
    launch_w4_dequant_g128(deqBlocks, stream, w_q4.data_ptr(), scales.data_ptr(), w_deq.data_ptr(), N, K);

    // Stage 2: Cube BF16 Matmul (A @ W_deq^T)
    TilingKey key{M, N, K};
    auto it = g_tiling_cache.find(key);
    if (it == g_tiling_cache.end()) {
        int32_t tileM = std::min<int32_t>(M, 128);
        int32_t tileN = std::min<int32_t>(N, 256);
        auto ascendcPlatform = platform_ascendc::PlatformAscendCManager::GetInstance("Ascend910B3");
        if (ascendcPlatform == nullptr) {
            ascendcPlatform = platform_ascendc::PlatformAscendCManager::GetInstance();
        }
        TORCH_CHECK(ascendcPlatform != nullptr,
                    "PlatformAscendCManager::GetInstance(Ascend910B3) returned nullptr; "
                    "verify CANN Ascend910B3 platform configuration");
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
    launch_cube_linear(it->second.blockDim, stream,
                       x.data_ptr(), w_deq.data_ptr(), out.data_ptr(),
                       M, N, K, it->second.tileM, it->second.tileN, &it->second.tiling);
    return out;
}

PYBIND11_MODULE(c2a_ext, m) {
    m.def("marlin_w4a16_forward", &marlin_w4a16_forward, "Ascend C W4A16 Group-128 Dequant + Cube GEMM");
}
BIND_EOF

cat << 'SOL_EOF' > solution.py
import torch
import torch_npu  # noqa: F401
import c2a_ext

def marlin_w4a16_dequant_gemm(
    x: torch.Tensor,
    w_q4: torch.Tensor,
    scales: torch.Tensor,
) -> torch.Tensor:
    return c2a_ext.marlin_w4a16_forward(x, w_q4, scales)
SOL_EOF

bash build.sh
python3 dev_bench.py
