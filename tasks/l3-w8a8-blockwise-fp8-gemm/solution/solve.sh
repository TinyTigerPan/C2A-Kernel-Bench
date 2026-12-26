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

constexpr int32_t MAX_G = 8;           // 8 K-blocks of 128 = 1024 FP8 elements
constexpr int32_t MAX_E = MAX_G * 128; // 1024 elements

union U32F32 {
    uint32_t u;
    float f;
};

class Fp8BlockDequantOracle {
public:
    __aicore__ inline Fp8BlockDequantOracle() {}

    __aicore__ inline void Init(
        GM_ADDR q_in, GM_ADDR sc_in, GM_ADDR bf_out,
        int32_t rows, int32_t K, int32_t rowGroupDiv) {
        this->rows = rows;
        this->K = K;
        this->numG = K / 128;
        this->rowGroupDiv = rowGroupDiv;
        int32_t scRows = (rowGroupDiv == 1) ? rows : (rows / rowGroupDiv);
        qGm.SetGlobalBuffer((__gm__ uint8_t*)q_in, (int64_t)rows * K);
        scGm.SetGlobalBuffer((__gm__ float*)sc_in, (int64_t)scRows * numG);
        outGm.SetGlobalBuffer((__gm__ bfloat16_t*)bf_out, (int64_t)rows * K);

        pipe.InitBuffer(lutBuf, 256 * sizeof(float));
        pipe.InitBuffer(qU8Buf, MAX_E * sizeof(uint8_t));
        pipe.InitBuffer(qHalfBuf, MAX_E * sizeof(half));
        pipe.InitBuffer(qOffBuf, MAX_E * sizeof(int32_t));
        pipe.InitBuffer(valFBuf, MAX_E * sizeof(float));
        pipe.InitBuffer(outBfBuf, MAX_E * sizeof(bfloat16_t));
        pipe.InitBuffer(scFBuf, 16 * sizeof(float));
    }

    __aicore__ inline void Process() {
        int32_t cid = GetBlockIdx();
        int32_t cnum = GetBlockNum();

        LocalTensor<float> fp8Lut = lutBuf.Get<float>();
        LocalTensor<uint8_t> qU8 = qU8Buf.Get<uint8_t>();
        LocalTensor<half> qHalf = qHalfBuf.Get<half>();
        LocalTensor<int32_t> qI32 = qOffBuf.Get<int32_t>();
        LocalTensor<uint32_t> qU32 = qOffBuf.Get<uint32_t>();
        LocalTensor<float> valF = valFBuf.Get<float>();
        LocalTensor<bfloat16_t> outBf = outBfBuf.Get<bfloat16_t>();
        LocalTensor<float> scF = scFBuf.Get<float>();

        // Exact bit-accurate IEEE FP8-E4M3FN LUT (normals + subnormals, zero host cmath!)
        for (int32_t b = 0; b < 256; ++b) {
            uint32_t sign = (static_cast<uint32_t>(b) & 0x80u) << 24;
            uint32_t exp = (static_cast<uint32_t>(b) >> 3) & 0xFu;
            uint32_t man = static_cast<uint32_t>(b) & 0x7u;
            U32F32 u;
            if (exp == 0u) {
                if (man == 0u) {
                    u.u = sign;
                } else {
                    uint32_t m = man;
                    int32_t e = -9;
                    while ((m & 0x8u) == 0u) { m <<= 1; e -= 1; }
                    uint32_t fExp = static_cast<uint32_t>(e + 3 + 127);
                    uint32_t fMan = (m & 0x7u) << 20;
                    u.u = sign | (fExp << 23) | fMan;
                }
            } else if (exp == 15u && man == 7u) {
                u.u = 0u;
            } else {
                uint32_t fExp = exp - 7u + 127u;
                uint32_t fMan = man << 20;
                u.u = sign | (fExp << 23) | fMan;
            }
            fp8Lut.SetValue(b, u.f);
        }
        PipeBarrier<PIPE_ALL>();

        int32_t gTiles = (numG + MAX_G - 1) / MAX_G;
        int64_t totalTasks = (int64_t)rows * gTiles;

        for (int64_t tid = cid; tid < totalTasks; tid += cnum) {
            int32_t r = static_cast<int32_t>(tid / gTiles);
            int32_t gt = static_cast<int32_t>(tid % gTiles);
            int32_t g0 = gt * MAX_G;
            int32_t curG = (numG - g0) < MAX_G ? (numG - g0) : MAX_G;
            int32_t curE = curG * 128;
            int32_t scRow = (rowGroupDiv == 1) ? r : (r / rowGroupDiv);

            DataCopy(qU8, qGm[(int64_t)r * K + g0 * 128], curE);
            DataCopyExtParams scParams{1, static_cast<uint32_t>(curG * sizeof(float)), 0, 0, 0};
            DataCopyPadExtParams<float> scPad{false, 0, 0, 0.0f};
            DataCopyPad(scF, scGm[(int64_t)scRow * numG + g0], scParams, scPad);
            PipeBarrier<PIPE_ALL>();

            Cast(qHalf, qU8, RoundMode::CAST_NONE, curE);
            PipeBarrier<PIPE_V>();
            Cast(qI32, qHalf, RoundMode::CAST_RINT, curE);
            PipeBarrier<PIPE_V>();
            ShiftLeft(qI32, qI32, 2, curE);
            PipeBarrier<PIPE_V>();

            Gather(valF, fp8Lut, qU32, 0u, static_cast<uint32_t>(curE));
            PipeBarrier<PIPE_ALL>();

            for (int32_t g = 0; g < curG; ++g) {
                Muls(valF[g * 128], valF[g * 128], scF.GetValue(g), 128);
            }
            PipeBarrier<PIPE_V>();

            Cast(outBf, valF, RoundMode::CAST_RINT, curE);
            PipeBarrier<PIPE_ALL>();
            DataCopy(outGm[(int64_t)r * K + g0 * 128], outBf, curE);
            PipeBarrier<PIPE_ALL>();
        }
    }

private:
    TPipe pipe;
    TBuf<TPosition::VECCALC> lutBuf, qU8Buf, qHalfBuf, qOffBuf, valFBuf, outBfBuf, scFBuf;
    GlobalTensor<uint8_t> qGm;
    GlobalTensor<float> scGm;
    GlobalTensor<bfloat16_t> outGm;
    int32_t rows, K, numG, rowGroupDiv;
};

extern "C" __global__ __aicore__ void fp8_block_dequant_kernel(
    GM_ADDR q_in, GM_ADDR sc_in, GM_ADDR bf_out,
    int32_t rows, int32_t K, int32_t rowGroupDiv) {
    Fp8BlockDequantOracle op;
    op.Init(q_in, sc_in, bf_out, rows, K, rowGroupDiv);
    op.Process();
}

void launch_fp8_block_dequant(uint32_t blockDim, void* stream,
                              void* q_in, void* sc_in, void* bf_out,
                              int32_t rows, int32_t K, int32_t rowGroupDiv) {
    fp8_block_dequant_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(q_in), reinterpret_cast<uint8_t*>(sc_in),
        reinterpret_cast<uint8_t*>(bf_out), rows, K, rowGroupDiv);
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
void launch_fp8_block_dequant(uint32_t blockDim, void* stream,
                              void* q_in, void* sc_in, void* bf_out,
                              int32_t rows, int32_t K, int32_t rowGroupDiv);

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

torch::Tensor w8a8_fp8_gemm_forward(
    torch::Tensor a_q, torch::Tensor b_q,
    torch::Tensor a_scale, torch::Tensor b_scale) {
    a_q = a_q.contiguous();
    b_q = b_q.contiguous();
    a_scale = a_scale.contiguous();
    b_scale = b_scale.contiguous();
    int32_t M = static_cast<int32_t>(a_q.size(0));
    int32_t K = static_cast<int32_t>(a_q.size(1));
    int32_t N = static_cast<int32_t>(b_q.size(0));
    TORCH_CHECK((K % 128) == 0 && (N % 128) == 0, "K and N must be multiples of 128");

    auto opts_bf = a_q.options().dtype(at::ScalarType::BFloat16);
    auto out = torch::empty({M, N}, opts_bf);
    if (M == 0) return out;

    auto a_bf = torch::empty({M, K}, opts_bf);
    auto b_bf = torch::empty({N, K}, opts_bf);
    auto stream = c10_npu::getCurrentNPUStream().stream();

    int64_t gTiles = ((K / 128) + 7) / 8;
    uint32_t blkA = static_cast<uint32_t>(std::min<int64_t>((int64_t)M * gTiles, 40));
    uint32_t blkB = static_cast<uint32_t>(std::min<int64_t>((int64_t)N * gTiles, 40));
    launch_fp8_block_dequant(blkA, stream, a_q.data_ptr(), a_scale.data_ptr(), a_bf.data_ptr(), M, K, 1);
    launch_fp8_block_dequant(blkB, stream, b_q.data_ptr(), b_scale.data_ptr(), b_bf.data_ptr(), N, K, 128);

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
    launch_cube_linear(it->second.blockDim, stream,
                       a_bf.data_ptr(), b_bf.data_ptr(), out.data_ptr(),
                       M, N, K, it->second.tileM, it->second.tileN, &it->second.tiling);
    return out;
}

PYBIND11_MODULE(c2a_ext, m) {
    m.def("w8a8_fp8_gemm_forward", &w8a8_fp8_gemm_forward, "Ascend C Blockwise FP8-E4M3FN Cube GEMM");
}
BIND_EOF

cat << 'SOL_EOF' > solution.py
import torch
import torch_npu  # noqa: F401
import c2a_ext

def w8a8_blockwise_fp8_gemm(
    a_q: torch.Tensor,
    b_q: torch.Tensor,
    a_scale: torch.Tensor,
    b_scale: torch.Tensor,
) -> torch.Tensor:
    return c2a_ext.w8a8_fp8_gemm_forward(a_q, b_q, a_scale, b_scale)
SOL_EOF

bash build.sh
python3 dev_bench.py
