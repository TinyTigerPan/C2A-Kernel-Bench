#!/usr/bin/env bash
set -euo pipefail
cd /workspace
mkdir -p csrc

cat << 'QK_EOF' > csrc/qk_cube_kernel.cpp
#define ASCENDC_CUBE_ONLY
#include "kernel_operator.h"
#include "lib/matmul_intf.h"
#include <cstdint>

using namespace AscendC;

// Batched Q_blk [G, 64, D] @ K_sel [G, Lsel, D]^T -> S [G, 64, Lsel] FP32
class SpargeQkCube {
public:
    __aicore__ inline SpargeQkCube() {}
    __aicore__ inline void Init(GM_ADDR q, GM_ADDR k_sel, GM_ADDR s_f32,
                                int32_t G, int32_t Lsel, int32_t D,
                                const TCubeTiling& tiling) {
        this->G = G; this->Lsel = Lsel; this->D = D;
        qGm.SetGlobalBuffer((__gm__ bfloat16_t*)q, (int64_t)G * 64 * D);
        kGm.SetGlobalBuffer((__gm__ bfloat16_t*)k_sel, (int64_t)G * Lsel * D);
        sGm.SetGlobalBuffer((__gm__ float*)s_f32, (int64_t)G * 64 * Lsel);
        mm.Init(&tiling, &pipe);
    }
    __aicore__ inline void Process() {
        int32_t cid = GetBlockIdx();
        int32_t cnum = GetBlockNum();
        for (int32_t g = cid; g < G; g += cnum) {
            mm.SetTail(64, Lsel, D);
            mm.SetTensorA(qGm[(int64_t)g * 64 * D], false);
            mm.SetTensorB(kGm[(int64_t)g * Lsel * D], true);
            mm.IterateAll(sGm[(int64_t)g * 64 * Lsel]);
            mm.End();
        }
    }
    using AType = matmul::MatmulType<TPosition::GM, CubeFormat::ND, bfloat16_t, false>;
    using BType = matmul::MatmulType<TPosition::GM, CubeFormat::ND, bfloat16_t, true>;
    using CType = matmul::MatmulType<TPosition::GM, CubeFormat::ND, float>;
    using BiasType = matmul::MatmulType<TPosition::GM, CubeFormat::ND, float>;
    matmul::Matmul<AType, BType, CType, BiasType> mm;
    TPipe pipe;
private:
    GlobalTensor<bfloat16_t> qGm, kGm;
    GlobalTensor<float> sGm;
    int32_t G, Lsel, D;
};

extern "C" __global__ __aicore__ void sparge_qk_cube_kernel(
    GM_ADDR q, GM_ADDR k_sel, GM_ADDR s_f32, int32_t G, int32_t Lsel, int32_t D, TCubeTiling tiling) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    SpargeQkCube op;
    op.Init(q, k_sel, s_f32, G, Lsel, D, tiling);
    op.Process();
}

void launch_sparge_qk_cube(uint32_t blk, void* stream, void* q, void* k_sel, void* s_f32,
                           int32_t G, int32_t Lsel, int32_t D, TCubeTiling* tiling) {
    sparge_qk_cube_kernel<<<blk, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(q), reinterpret_cast<uint8_t*>(k_sel), reinterpret_cast<uint8_t*>(s_f32),
        G, Lsel, D, tiling);
}
QK_EOF

cat << 'PV_EOF' > csrc/pv_cube_kernel.cpp
#define ASCENDC_CUBE_ONLY
#include "kernel_operator.h"
#include "lib/matmul_intf.h"
#include <cstdint>

using namespace AscendC;

// Batched P_bf [G, 64, Lsel] @ V_sel [G, Lsel, D] -> Out [G, 64, D] BF16
class SpargePvCube {
public:
    __aicore__ inline SpargePvCube() {}
    __aicore__ inline void Init(GM_ADDR p_bf, GM_ADDR v_sel, GM_ADDR out_bf,
                                int32_t G, int32_t Lsel, int32_t D,
                                const TCubeTiling& tiling) {
        this->G = G; this->Lsel = Lsel; this->D = D;
        pGm.SetGlobalBuffer((__gm__ bfloat16_t*)p_bf, (int64_t)G * 64 * Lsel);
        vGm.SetGlobalBuffer((__gm__ bfloat16_t*)v_sel, (int64_t)G * Lsel * D);
        oGm.SetGlobalBuffer((__gm__ bfloat16_t*)out_bf, (int64_t)G * 64 * D);
        mm.Init(&tiling, &pipe);
    }
    __aicore__ inline void Process() {
        int32_t cid = GetBlockIdx();
        int32_t cnum = GetBlockNum();
        for (int32_t g = cid; g < G; g += cnum) {
            mm.SetTail(64, D, Lsel);
            mm.SetTensorA(pGm[(int64_t)g * 64 * Lsel], false);
            mm.SetTensorB(vGm[(int64_t)g * Lsel * D], false);
            mm.IterateAll(oGm[(int64_t)g * 64 * D]);
            mm.End();
        }
    }
    using AType = matmul::MatmulType<TPosition::GM, CubeFormat::ND, bfloat16_t, false>;
    using BType = matmul::MatmulType<TPosition::GM, CubeFormat::ND, bfloat16_t, false>;
    using CType = matmul::MatmulType<TPosition::GM, CubeFormat::ND, bfloat16_t>;
    using BiasType = matmul::MatmulType<TPosition::GM, CubeFormat::ND, float>;
    matmul::Matmul<AType, BType, CType, BiasType> mm;
    TPipe pipe;
private:
    GlobalTensor<bfloat16_t> pGm, vGm, oGm;
    int32_t G, Lsel, D;
};

extern "C" __global__ __aicore__ void sparge_pv_cube_kernel(
    GM_ADDR p_bf, GM_ADDR v_sel, GM_ADDR out_bf, int32_t G, int32_t Lsel, int32_t D, TCubeTiling tiling) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    SpargePvCube op;
    op.Init(p_bf, v_sel, out_bf, G, Lsel, D, tiling);
    op.Process();
}

void launch_sparge_pv_cube(uint32_t blk, void* stream, void* p_bf, void* v_sel, void* out_bf,
                           int32_t G, int32_t Lsel, int32_t D, TCubeTiling* tiling) {
    sparge_pv_cube_kernel<<<blk, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(p_bf), reinterpret_cast<uint8_t*>(v_sel), reinterpret_cast<uint8_t*>(out_bf),
        G, Lsel, D, tiling);
}
PV_EOF

cat << 'DUM_EOF' > csrc/pv_dummy.cpp
#include "kernel_operator.h"
extern "C" __global__ __aicore__ void sparge_pv_dummy_aiv(GM_ADDR x) {}
DUM_EOF

cat << 'VEC_EOF' > csrc/vec_kernel.cpp
#include "kernel_operator.h"
#include <cstdint>

using namespace AscendC;

// Kernel 1: Mean pool Q,K per 64-token block + Top-K block selection per query block
class SpargePoolSelectKernel {
public:
    __aicore__ inline void Init(GM_ADDR q, GM_ADDR k, GM_ADDR sel_idx,
                                int32_t BH, int32_t S, int32_t D, int32_t Kkeep, float sm_scale) {
        this->BH = BH; this->S = S; this->D = D; this->NB = S / 64; this->Kkeep = Kkeep; this->sm_scale = sm_scale;
        qGm.SetGlobalBuffer((__gm__ bfloat16_t*)q, (int64_t)BH * S * D);
        kGm.SetGlobalBuffer((__gm__ bfloat16_t*)k, (int64_t)BH * S * D);
        selGm.SetGlobalBuffer((__gm__ int32_t*)sel_idx, (int64_t)BH * NB * Kkeep);

        pipe.InitBuffer(inBfBuf, 64 * 128 * sizeof(bfloat16_t));
        pipe.InitBuffer(inF32Buf, 64 * 128 * sizeof(float));
        pipe.InitBuffer(qmBuf, 64 * 128 * sizeof(float)); // max NB <= 64
        pipe.InitBuffer(kmBuf, 64 * 128 * sizeof(float));
        pipe.InitBuffer(tmpBuf, 128 * sizeof(float));
        pipe.InitBuffer(redBuf, 16 * sizeof(float));
        pipe.InitBuffer(outIdxBuf, 64 * sizeof(int32_t));
    }

    __aicore__ inline void PoolHead(
        GlobalTensor<bfloat16_t>& src, LocalTensor<float>& dstMeans, int32_t bh,
        LocalTensor<bfloat16_t>& inBf, LocalTensor<float>& inF) {
        for (int32_t b = 0; b < NB; ++b) {
            DataCopy(inBf, src[((int64_t)bh * S + (int64_t)b * 64) * D], 64 * D);
            PipeBarrier<PIPE_ALL>();
            Cast(inF, inBf, RoundMode::CAST_NONE, 64 * D);
            PipeBarrier<PIPE_V>();
            for (int32_t stride = 32; stride >= 1; stride >>= 1) {
                Add(inF, inF, inF[stride * D], stride * D);
                PipeBarrier<PIPE_V>();
            }
            Muls(dstMeans[b * D], inF, 1.0f / 64.0f, D);
            PipeBarrier<PIPE_V>();
        }
    }

    __aicore__ inline void Process() {
        int32_t cid = GetBlockIdx();
        int32_t cnum = GetBlockNum();
        LocalTensor<bfloat16_t> inBf = inBfBuf.Get<bfloat16_t>();
        LocalTensor<float> inF = inF32Buf.Get<float>();
        LocalTensor<float> qm = qmBuf.Get<float>();
        LocalTensor<float> km = kmBuf.Get<float>();
        LocalTensor<float> tmp = tmpBuf.Get<float>();
        LocalTensor<float> red = redBuf.Get<float>();
        LocalTensor<int32_t> outIdx = outIdxBuf.Get<int32_t>();

        float sc[64];
        uint8_t used[64];
        DataCopyExtParams cpIdx{1, (uint32_t)(Kkeep * 4), 0, 0, 0};

        for (int32_t bh = cid; bh < BH; bh += cnum) {
            PoolHead(qGm, qm, bh, inBf, inF);
            PoolHead(kGm, km, bh, inBf, inF);

            for (int32_t qb = 0; qb < NB; ++qb) {
                for (int32_t kb = 0; kb < NB; ++kb) {
                    Mul(tmp, qm[qb * D], km[kb * D], D);
                    PipeBarrier<PIPE_V>();
                    if (D == 128) {
                        Add(tmp, tmp, tmp[64], 64);
                        PipeBarrier<PIPE_V>();
                    }
                    WholeReduceSum(red, tmp, 64, 1, 1, 1, 8);
                    PipeBarrier<PIPE_ALL>();
                    sc[kb] = red.GetValue(0) * sm_scale;
                    used[kb] = 0;
                }
                // Deterministic Top-K (ties broken by smaller kb)
                for (int32_t t = 0; t < Kkeep; ++t) {
                    int32_t bestK = -1;
                    float bestV = -1e38f;
                    for (int32_t kb = 0; kb < NB; ++kb) {
                        if (!used[kb]) {
                            if (bestK < 0 || sc[kb] > bestV) {
                                bestV = sc[kb];
                                bestK = kb;
                            }
                        }
                    }
                    used[bestK] = 1;
                    outIdx.SetValue(t, bestK);
                }
                PipeBarrier<PIPE_ALL>();
                DataCopyPad(selGm[((int64_t)bh * NB + qb) * Kkeep], outIdx, cpIdx);
                PipeBarrier<PIPE_ALL>();
            }
        }
    }
private:
    TPipe pipe;
    TBuf<TPosition::VECCALC> inBfBuf, inF32Buf, qmBuf, kmBuf, tmpBuf, redBuf, outIdxBuf;
    GlobalTensor<bfloat16_t> qGm, kGm;
    GlobalTensor<int32_t> selGm;
    int32_t BH, S, D, NB, Kkeep;
    float sm_scale;
};

// Kernel 2: Gather selected KV blocks [BH*NB, Kkeep*64, D] BF16
class SpargeGatherKvKernel {
public:
    __aicore__ inline void Init(GM_ADDR k, GM_ADDR v, GM_ADDR sel_idx, GM_ADDR k_sel, GM_ADDR v_sel,
                                int32_t BH, int32_t S, int32_t D, int32_t Kkeep) {
        this->BH = BH; this->S = S; this->D = D; this->NB = S / 64; this->Kkeep = Kkeep;
        kGm.SetGlobalBuffer((__gm__ bfloat16_t*)k, (int64_t)BH * S * D);
        vGm.SetGlobalBuffer((__gm__ bfloat16_t*)v, (int64_t)BH * S * D);
        selGm.SetGlobalBuffer((__gm__ int32_t*)sel_idx, (int64_t)BH * NB * Kkeep);
        ksGm.SetGlobalBuffer((__gm__ bfloat16_t*)k_sel, (int64_t)BH * NB * Kkeep * 64 * D);
        vsGm.SetGlobalBuffer((__gm__ bfloat16_t*)v_sel, (int64_t)BH * NB * Kkeep * 64 * D);
        pipe.InitBuffer(idxBuf, 8 * sizeof(int32_t));
        pipe.InitBuffer(blkBuf, 64 * 128 * sizeof(bfloat16_t));
    }
    __aicore__ inline void Process() {
        int32_t cid = GetBlockIdx();
        int32_t cnum = GetBlockNum();
        int32_t totalJobs = BH * NB * Kkeep;
        LocalTensor<int32_t> idxL = idxBuf.Get<int32_t>();
        LocalTensor<bfloat16_t> blkL = blkBuf.Get<bfloat16_t>();
        DataCopyPadExtParams<int32_t> padI{false, 0, 0, 0};
        DataCopyExtParams cp1i{1, 4, 0, 0, 0};
        int32_t elems = 64 * D;

        for (int32_t job = cid; job < totalJobs; job += cnum) {
            int32_t bh = job / (NB * Kkeep);
            DataCopyPad(idxL, selGm[job], cp1i, padI);
            PipeBarrier<PIPE_ALL>();
            int32_t kb = idxL.GetValue(0);

            int64_t srcOff = ((int64_t)bh * S + (int64_t)kb * 64) * D;
            int64_t dstOff = (int64_t)job * elems;

            DataCopy(blkL, kGm[srcOff], elems);
            PipeBarrier<PIPE_ALL>();
            DataCopy(ksGm[dstOff], blkL, elems);
            PipeBarrier<PIPE_ALL>();

            DataCopy(blkL, vGm[srcOff], elems);
            PipeBarrier<PIPE_ALL>();
            DataCopy(vsGm[dstOff], blkL, elems);
            PipeBarrier<PIPE_ALL>();
        }
    }
private:
    TPipe pipe;
    TBuf<TPosition::VECCALC> idxBuf, blkBuf;
    GlobalTensor<bfloat16_t> kGm, vGm, ksGm, vsGm;
    GlobalTensor<int32_t> selGm;
    int32_t BH, S, D, NB, Kkeep;
};

// Kernel 3: Scale + Exact FP32 Softmax over Lsel = Kkeep * 64 -> BF16
class SpargeScaleSoftmaxKernel {
public:
    __aicore__ inline void Init(GM_ADDR s_f32, GM_ADDR p_bf, int32_t totalRows, int32_t Lsel, float sm_scale) {
        this->totalRows = totalRows; this->Lsel = Lsel; this->reps = Lsel / 64; this->sm_scale = sm_scale;
        sGm.SetGlobalBuffer((__gm__ float*)s_f32, (int64_t)totalRows * Lsel);
        pGm.SetGlobalBuffer((__gm__ bfloat16_t*)p_bf, (int64_t)totalRows * Lsel);
        pipe.InitBuffer(rowBuf, 2048 * sizeof(float));
        pipe.InitBuffer(outBfBuf, 2048 * sizeof(bfloat16_t));
        pipe.InitBuffer(redBuf, 128 * sizeof(float));
        pipe.InitBuffer(scBuf, 8 * sizeof(float));
    }
    __aicore__ inline void Process() {
        int32_t cid = GetBlockIdx();
        int32_t cnum = GetBlockNum();
        LocalTensor<float> rowL = rowBuf.Get<float>();
        LocalTensor<bfloat16_t> outBf = outBfBuf.Get<bfloat16_t>();
        LocalTensor<float> redL = redBuf.Get<float>();
        LocalTensor<float> scL = scBuf.Get<float>();

        for (int32_t r = cid; r < totalRows; r += cnum) {
            int64_t off = (int64_t)r * Lsel;
            DataCopy(rowL, sGm[off], Lsel);
            PipeBarrier<PIPE_ALL>();
            Muls(rowL, rowL, sm_scale, Lsel);
            PipeBarrier<PIPE_V>();

            WholeReduceMax(redL, rowL, 64, reps, 1, 1, 8);
            PipeBarrier<PIPE_ALL>();
            float rMax = redL.GetValue(0);
            for (int32_t k = 1; k < reps; ++k) {
                float v = redL.GetValue(k * 2);
                if (v > rMax) rMax = v;
            }

            Adds(rowL, rowL, -rMax, Lsel);
            PipeBarrier<PIPE_V>();
            Exp(rowL, rowL, Lsel);
            PipeBarrier<PIPE_V>();

            WholeReduceSum(redL, rowL, 64, reps, 1, 1, 8);
            PipeBarrier<PIPE_ALL>();
            float rSum = 0.0f;
            if (reps > 1) {
                WholeReduceSum(scL, redL, reps, 1, 1, 1, 8);
                PipeBarrier<PIPE_ALL>();
                rSum = scL.GetValue(0);
            } else {
                rSum = redL.GetValue(0);
            }

            Muls(rowL, rowL, 1.0f / rSum, Lsel);
            PipeBarrier<PIPE_V>();
            Cast(outBf, rowL, RoundMode::CAST_RINT, Lsel);
            PipeBarrier<PIPE_ALL>();
            DataCopy(pGm[off], outBf, Lsel);
            PipeBarrier<PIPE_ALL>();
        }
    }
private:
    TPipe pipe;
    TBuf<TPosition::VECCALC> rowBuf, outBfBuf, redBuf, scBuf;
    GlobalTensor<float> sGm;
    GlobalTensor<bfloat16_t> pGm;
    int32_t totalRows, Lsel, reps;
    float sm_scale;
};

extern "C" __global__ __aicore__ void sparge_pool_select_kernel(
    GM_ADDR q, GM_ADDR k, GM_ADDR sel_idx, int32_t BH, int32_t S, int32_t D, int32_t Kkeep, float sm_scale) {
    SpargePoolSelectKernel op;
    op.Init(q, k, sel_idx, BH, S, D, Kkeep, sm_scale);
    op.Process();
}

extern "C" __global__ __aicore__ void sparge_gather_kv_kernel(
    GM_ADDR k, GM_ADDR v, GM_ADDR sel_idx, GM_ADDR k_sel, GM_ADDR v_sel,
    int32_t BH, int32_t S, int32_t D, int32_t Kkeep) {
    SpargeGatherKvKernel op;
    op.Init(k, v, sel_idx, k_sel, v_sel, BH, S, D, Kkeep);
    op.Process();
}

extern "C" __global__ __aicore__ void sparge_scale_softmax_kernel(
    GM_ADDR s_f32, GM_ADDR p_bf, int32_t totalRows, int32_t Lsel, float sm_scale) {
    SpargeScaleSoftmaxKernel op;
    op.Init(s_f32, p_bf, totalRows, Lsel, sm_scale);
    op.Process();
}

void launch_sparge_pool_select(uint32_t blk, void* stream, void* q, void* k, void* sel_idx,
                               int32_t BH, int32_t S, int32_t D, int32_t Kkeep, float sm_scale) {
    sparge_pool_select_kernel<<<blk, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(q), reinterpret_cast<uint8_t*>(k), reinterpret_cast<uint8_t*>(sel_idx),
        BH, S, D, Kkeep, sm_scale);
}
void launch_sparge_gather_kv(uint32_t blk, void* stream, void* k, void* v, void* sel_idx, void* k_sel, void* v_sel,
                             int32_t BH, int32_t S, int32_t D, int32_t Kkeep) {
    sparge_gather_kv_kernel<<<blk, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(k), reinterpret_cast<uint8_t*>(v), reinterpret_cast<uint8_t*>(sel_idx),
        reinterpret_cast<uint8_t*>(k_sel), reinterpret_cast<uint8_t*>(v_sel), BH, S, D, Kkeep);
}
void launch_sparge_scale_softmax(uint32_t blk, void* stream, void* s_f32, void* p_bf,
                                 int32_t totalRows, int32_t Lsel, float sm_scale) {
    sparge_scale_softmax_kernel<<<blk, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(s_f32), reinterpret_cast<uint8_t*>(p_bf), totalRows, Lsel, sm_scale);
}
VEC_EOF

cat << 'BIND_EOF' > csrc/binding.cpp
#include <pybind11/pybind11.h>
#include <torch/extension.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "lib/matmul/matmul_tiling.h"
#include <cstdint>
#include <unordered_map>

void launch_sparge_pool_select(uint32_t blk, void* stream, void* q, void* k, void* sel_idx,
                               int32_t BH, int32_t S, int32_t D, int32_t Kkeep, float sm_scale);
void launch_sparge_gather_kv(uint32_t blk, void* stream, void* k, void* v, void* sel_idx, void* k_sel, void* v_sel,
                             int32_t BH, int32_t S, int32_t D, int32_t Kkeep);
void launch_sparge_qk_cube(uint32_t blk, void* stream, void* q, void* k_sel, void* s_f32,
                           int32_t G, int32_t Lsel, int32_t D, TCubeTiling* tiling);
void launch_sparge_scale_softmax(uint32_t blk, void* stream, void* s_f32, void* p_bf,
                                 int32_t totalRows, int32_t Lsel, float sm_scale);
void launch_sparge_pv_cube(uint32_t blk, void* stream, void* p_bf, void* v_sel, void* out_bf,
                           int32_t G, int32_t Lsel, int32_t D, TCubeTiling* tiling);

namespace {
struct Key2 {
    int32_t a, b;
    bool operator==(const Key2& o) const { return a == o.a && b == o.b; }
};
struct Key2Hash {
    size_t operator()(const Key2& k) const { return ((size_t)k.a * 1000003ULL) ^ (size_t)k.b; }
};
std::unordered_map<Key2, TCubeTiling, Key2Hash> g_qk_cache;
std::unordered_map<Key2, TCubeTiling, Key2Hash> g_pv_cache;
} // namespace

torch::Tensor sparge_block_sparse_video_attn_forward(
    torch::Tensor q, torch::Tensor k, torch::Tensor v, int64_t keep_blocks, double sm_scale) {
    TORCH_CHECK(q.dim() == 4 && k.dim() == 4 && v.dim() == 4, "q, k, v must be 4D [B, H, S, D]");
    TORCH_CHECK(k.sizes() == q.sizes() && v.sizes() == q.sizes(), "q, k, v shapes must match");
    TORCH_CHECK(q.scalar_type() == at::ScalarType::BFloat16 &&
                k.scalar_type() == at::ScalarType::BFloat16 &&
                v.scalar_type() == at::ScalarType::BFloat16, "q, k, v must be bfloat16");
    q = q.contiguous();
    k = k.contiguous();
    v = v.contiguous();

    int32_t B = (int32_t)q.size(0);
    int32_t H = (int32_t)q.size(1);
    int32_t S = (int32_t)q.size(2);
    int32_t D = (int32_t)q.size(3);
    TORCH_CHECK(B > 0 && H > 0, "B and H must be positive");
    TORCH_CHECK(S >= 64 && (S % 64) == 0, "S must be a positive multiple of 64, got ", S);
    int32_t BH = B * H;
    int32_t NB = S / 64;
    TORCH_CHECK(NB >= 1 && NB <= 64, "S/64 must satisfy 1 <= S/64 <= 64, got ", NB);
    TORCH_CHECK(D == 64 || D == 128, "D must be 64 or 128, got ", D);
    TORCH_CHECK(keep_blocks >= 1 && keep_blocks <= 32,
                "keep_blocks must satisfy 1 <= keep_blocks <= 32, got ", keep_blocks);
    int32_t Kkeep = std::min<int32_t>((int32_t)keep_blocks, NB);
    int32_t G = BH * NB;
    int32_t Lsel = Kkeep * 64;

    auto opts_bf = q.options().dtype(at::ScalarType::BFloat16);
    auto opts_f32 = q.options().dtype(at::ScalarType::Float);
    auto opts_i32 = q.options().dtype(at::ScalarType::Int);

    auto sel_idx = torch::empty({G, Kkeep}, opts_i32);
    auto k_sel = torch::empty({G, Lsel, D}, opts_bf);
    auto v_sel = torch::empty({G, Lsel, D}, opts_bf);
    auto s_f32 = torch::empty({G, 64, Lsel}, opts_f32);
    auto p_bf = torch::empty({G, 64, Lsel}, opts_bf);
    auto out = torch::empty({B, H, S, D}, opts_bf);

    auto stream = c10_npu::getCurrentNPUStream().stream();

    launch_sparge_pool_select((uint32_t)std::min<int32_t>(BH, 40), stream,
                              q.data_ptr(), k.data_ptr(), sel_idx.data_ptr(),
                              BH, S, D, Kkeep, (float)sm_scale);
    launch_sparge_gather_kv((uint32_t)std::min<int32_t>(G * Kkeep, 40), stream,
                            k.data_ptr(), v.data_ptr(), sel_idx.data_ptr(),
                            k_sel.data_ptr(), v_sel.data_ptr(), BH, S, D, Kkeep);

    Key2 key{Lsel, D};
    auto itQk = g_qk_cache.find(key);
    if (itQk == g_qk_cache.end()) {
        auto plat = platform_ascendc::PlatformAscendCManager::GetInstance("Ascend910B3");
        if (plat == nullptr) {
            plat = platform_ascendc::PlatformAscendCManager::GetInstance();
        }
        TORCH_CHECK(plat != nullptr, "PlatformAscendCManager::GetInstance returned nullptr");
        matmul_tiling::MatmulApiTiling mmTiling(*plat);
        mmTiling.SetAType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, matmul_tiling::DataType::DT_BF16, false);
        mmTiling.SetBType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, matmul_tiling::DataType::DT_BF16, true);
        mmTiling.SetCType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, matmul_tiling::DataType::DT_FLOAT);
        mmTiling.SetBias(false);
        mmTiling.SetOrgShape(64, Lsel, D);
        mmTiling.SetShape(64, Lsel, D);
        mmTiling.SetBufferSpace(-1, -1, -1);
        TCubeTiling t{};
        TORCH_CHECK(mmTiling.GetTiling(t) != -1, "Sparge QK MatmulApiTiling failed");
        itQk = g_qk_cache.emplace(key, t).first;
    }
    launch_sparge_qk_cube((uint32_t)std::min<int32_t>(G, 20), stream,
                          q.data_ptr(), k_sel.data_ptr(), s_f32.data_ptr(), G, Lsel, D, &itQk->second);

    launch_sparge_scale_softmax((uint32_t)std::min<int32_t>(BH * S, 40), stream,
                                s_f32.data_ptr(), p_bf.data_ptr(), BH * S, Lsel, (float)sm_scale);

    auto itPv = g_pv_cache.find(key);
    if (itPv == g_pv_cache.end()) {
        auto plat = platform_ascendc::PlatformAscendCManager::GetInstance("Ascend910B3");
        if (plat == nullptr) {
            plat = platform_ascendc::PlatformAscendCManager::GetInstance();
        }
        TORCH_CHECK(plat != nullptr, "PlatformAscendCManager::GetInstance returned nullptr");
        matmul_tiling::MatmulApiTiling mmTiling(*plat);
        mmTiling.SetAType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, matmul_tiling::DataType::DT_BF16, false);
        mmTiling.SetBType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, matmul_tiling::DataType::DT_BF16, false);
        mmTiling.SetCType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, matmul_tiling::DataType::DT_BF16);
        mmTiling.SetBias(false);
        mmTiling.SetOrgShape(64, D, Lsel);
        mmTiling.SetShape(64, D, Lsel);
        mmTiling.SetBufferSpace(-1, -1, -1);
        TCubeTiling t{};
        TORCH_CHECK(mmTiling.GetTiling(t) != -1, "Sparge PV MatmulApiTiling failed");
        itPv = g_pv_cache.emplace(key, t).first;
    }
    launch_sparge_pv_cube((uint32_t)std::min<int32_t>(G, 20), stream,
                          p_bf.data_ptr(), v_sel.data_ptr(), out.data_ptr(), G, Lsel, D, &itPv->second);

    return out;
}

PYBIND11_MODULE(c2a_ext, m) {
    m.def("sparge_block_sparse_video_attn_forward", &sparge_block_sparse_video_attn_forward,
          "Ascend C SpargeAttn Block-Sparse Video Attention");
}
BIND_EOF

cat << 'SOL_EOF' > solution.py
import torch
import torch_npu  # noqa: F401

_c2a_ext = None

def _ext():
    global _c2a_ext
    if _c2a_ext is None:
        import c2a_ext
        _c2a_ext = c2a_ext
    return _c2a_ext

def sparge_block_sparse_video_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    keep_blocks: int,
    sm_scale: float,
) -> torch.Tensor:
    return _ext().sparge_block_sparse_video_attn_forward(q, k, v, int(keep_blocks), float(sm_scale))
SOL_EOF

bash build.sh
python3 dev_bench.py
