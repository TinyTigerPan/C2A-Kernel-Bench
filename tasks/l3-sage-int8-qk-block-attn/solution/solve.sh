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

// Batched INT8 x INT8 -> INT32 QK Cube Matmul: [BH, S, D] @ [BH, S, D]^T -> [BH, S, S]
class SageInt8QkCube {
public:
    __aicore__ inline SageInt8QkCube() {}
    __aicore__ inline void Init(GM_ADDR q_i8, GM_ADDR k_i8, GM_ADDR s_i32,
                                int32_t BH, int32_t S, int32_t D,
                                int32_t tileM, int32_t tileN,
                                const TCubeTiling& tiling) {
        this->BH = BH; this->S = S; this->D = D;
        this->tileM = tileM; this->tileN = tileN;
        qGm.SetGlobalBuffer((__gm__ int8_t*)q_i8, (int64_t)BH * S * D);
        kGm.SetGlobalBuffer((__gm__ int8_t*)k_i8, (int64_t)BH * S * D);
        sGm.SetGlobalBuffer((__gm__ int32_t*)s_i32, (int64_t)BH * S * S);
        mm.Init(&tiling, &pipe);
    }
    __aicore__ inline void Process() {
        int32_t mTiles = (S + tileM - 1) / tileM;
        int32_t nTiles = (S + tileN - 1) / tileN;
        int32_t tilesPerHead = mTiles * nTiles;
        int32_t totalTiles = BH * tilesPerHead;
        int32_t cid = GetBlockIdx();
        int32_t cnum = GetBlockNum();
        for (int32_t t = cid; t < totalTiles; t += cnum) {
            int32_t bh = t / tilesPerHead;
            int32_t rem = t % tilesPerHead;
            int32_t mt = rem / nTiles;
            int32_t nt = rem % nTiles;
            int32_t mOff = mt * tileM;
            int32_t nOff = nt * tileN;
            int32_t curM = (S - mOff) < tileM ? (S - mOff) : tileM;
            int32_t curN = (S - nOff) < tileN ? (S - nOff) : tileN;
            mm.SetTail(curM, curN, D);
            mm.SetTensorA(qGm[((int64_t)bh * S + mOff) * D], false);
            mm.SetTensorB(kGm[((int64_t)bh * S + nOff) * D], true);
            mm.IterateAll(sGm[(int64_t)bh * S * S + (int64_t)mOff * S + nOff]);
            mm.End();
        }
    }
    using AType = matmul::MatmulType<TPosition::GM, CubeFormat::ND, int8_t, false>;
    using BType = matmul::MatmulType<TPosition::GM, CubeFormat::ND, int8_t, true>;
    using CType = matmul::MatmulType<TPosition::GM, CubeFormat::ND, int32_t>;
    using BiasType = matmul::MatmulType<TPosition::GM, CubeFormat::ND, int32_t>;
    matmul::Matmul<AType, BType, CType, BiasType> mm;
    TPipe pipe;
private:
    GlobalTensor<int8_t> qGm, kGm;
    GlobalTensor<int32_t> sGm;
    int32_t BH, S, D, tileM, tileN;
};

extern "C" __global__ __aicore__ void sage_int8_qk_cube_kernel(
    GM_ADDR q_i8, GM_ADDR k_i8, GM_ADDR s_i32,
    int32_t BH, int32_t S, int32_t D, int32_t tileM, int32_t tileN,
    TCubeTiling tiling) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    SageInt8QkCube op;
    op.Init(q_i8, k_i8, s_i32, BH, S, D, tileM, tileN, tiling);
    op.Process();
}

void launch_sage_int8_qk_cube(uint32_t blockDim, void* stream,
                              void* q_i8, void* k_i8, void* s_i32,
                              int32_t BH, int32_t S, int32_t D, int32_t tileM, int32_t tileN,
                              TCubeTiling* tiling) {
    sage_int8_qk_cube_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(q_i8), reinterpret_cast<uint8_t*>(k_i8), reinterpret_cast<uint8_t*>(s_i32),
        BH, S, D, tileM, tileN, tiling);
}
QK_EOF

cat << 'PV_EOF' > csrc/pv_cube_kernel.cpp
#define ASCENDC_CUBE_ONLY
#include "kernel_operator.h"
#include "lib/matmul_intf.h"
#include <cstdint>

using namespace AscendC;

// Batched BF16 x BF16 -> BF16 PV Cube Matmul: [BH, S, S] @ [BH, S, D] -> [BH, S, D]
class SageBf16PvCube {
public:
    __aicore__ inline SageBf16PvCube() {}
    __aicore__ inline void Init(GM_ADDR p_bf, GM_ADDR v_bf, GM_ADDR o_bf,
                                int32_t BH, int32_t S, int32_t D,
                                int32_t tileM, int32_t tileN,
                                const TCubeTiling& tiling) {
        this->BH = BH; this->S = S; this->D = D;
        this->tileM = tileM; this->tileN = tileN;
        pGm.SetGlobalBuffer((__gm__ bfloat16_t*)p_bf, (int64_t)BH * S * S);
        vGm.SetGlobalBuffer((__gm__ bfloat16_t*)v_bf, (int64_t)BH * S * D);
        oGm.SetGlobalBuffer((__gm__ bfloat16_t*)o_bf, (int64_t)BH * S * D);
        mm.Init(&tiling, &pipe);
    }
    __aicore__ inline void Process() {
        int32_t mTiles = (S + tileM - 1) / tileM;
        int32_t nTiles = (D + tileN - 1) / tileN;
        int32_t tilesPerHead = mTiles * nTiles;
        int32_t totalTiles = BH * tilesPerHead;
        int32_t cid = GetBlockIdx();
        int32_t cnum = GetBlockNum();
        for (int32_t t = cid; t < totalTiles; t += cnum) {
            int32_t bh = t / tilesPerHead;
            int32_t rem = t % tilesPerHead;
            int32_t mt = rem / nTiles;
            int32_t nt = rem % nTiles;
            int32_t mOff = mt * tileM;
            int32_t nOff = nt * tileN;
            int32_t curM = (S - mOff) < tileM ? (S - mOff) : tileM;
            int32_t curN = (D - nOff) < tileN ? (D - nOff) : tileN;
            mm.SetTail(curM, curN, S);
            mm.SetTensorA(pGm[(int64_t)bh * S * S + (int64_t)mOff * S], false);
            mm.SetTensorB(vGm[(int64_t)bh * S * D + nOff], false);
            mm.IterateAll(oGm[((int64_t)bh * S + mOff) * D + nOff]);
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
    int32_t BH, S, D, tileM, tileN;
};

extern "C" __global__ __aicore__ void sage_bf16_pv_cube_kernel(
    GM_ADDR p_bf, GM_ADDR v_bf, GM_ADDR o_bf,
    int32_t BH, int32_t S, int32_t D, int32_t tileM, int32_t tileN,
    TCubeTiling tiling) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    SageBf16PvCube op;
    op.Init(p_bf, v_bf, o_bf, BH, S, D, tileM, tileN, tiling);
    op.Process();
}

void launch_sage_bf16_pv_cube(uint32_t blockDim, void* stream,
                              void* p_bf, void* v_bf, void* o_bf,
                              int32_t BH, int32_t S, int32_t D, int32_t tileM, int32_t tileN,
                              TCubeTiling* tiling) {
    sage_bf16_pv_cube_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(p_bf), reinterpret_cast<uint8_t*>(v_bf), reinterpret_cast<uint8_t*>(o_bf),
        BH, S, D, tileM, tileN, tiling);
}
PV_EOF

cat << 'DUM_EOF' > csrc/pv_dummy.cpp
#include "kernel_operator.h"
extern "C" __global__ __aicore__ void pv_dummy_aiv(GM_ADDR x) {}
DUM_EOF

cat << 'VEC_EOF' > csrc/vec_kernel.cpp
#include "kernel_operator.h"
#include <cstdint>

using namespace AscendC;

// Kernel 1: Compute per-head K mean [BH, D] FP32
class SageKMeanKernel {
public:
    __aicore__ inline void Init(GM_ADDR k, GM_ADDR k_mean, int32_t BH, int32_t S, int32_t D) {
        this->BH = BH; this->S = S; this->D = D;
        kGm.SetGlobalBuffer((__gm__ bfloat16_t*)k, (int64_t)BH * S * D);
        kmGm.SetGlobalBuffer((__gm__ float*)k_mean, (int64_t)BH * D);
        pipe.InitBuffer(inBfBuf, 64 * 128 * sizeof(bfloat16_t));
        pipe.InitBuffer(inF32Buf, 64 * 128 * sizeof(float));
        pipe.InitBuffer(accBuf, 128 * sizeof(float));
    }
    __aicore__ inline void Process() {
        int32_t cid = GetBlockIdx();
        int32_t cnum = GetBlockNum();
        LocalTensor<bfloat16_t> inBf = inBfBuf.Get<bfloat16_t>();
        LocalTensor<float> inF = inF32Buf.Get<float>();
        LocalTensor<float> acc = accBuf.Get<float>();
        int32_t nb = S / 64;
        float invS = 1.0f / static_cast<float>(S);

        for (int32_t bh = cid; bh < BH; bh += cnum) {
            Duplicate(acc, 0.0f, D);
            PipeBarrier<PIPE_V>();
            for (int32_t b = 0; b < nb; ++b) {
                DataCopy(inBf, kGm[((int64_t)bh * S + b * 64) * D], 64 * D);
                PipeBarrier<PIPE_ALL>();
                Cast(inF, inBf, RoundMode::CAST_NONE, 64 * D);
                PipeBarrier<PIPE_V>();
                // Tree reduce 64 rows -> 1 row of D floats
                for (int32_t stride = 32; stride >= 1; stride >>= 1) {
                    Add(inF, inF, inF[stride * D], stride * D);
                    PipeBarrier<PIPE_V>();
                }
                Add(acc, acc, inF, D);
                PipeBarrier<PIPE_V>();
            }
            Muls(acc, acc, invS, D);
            PipeBarrier<PIPE_ALL>();
            DataCopy(kmGm[(int64_t)bh * D], acc, D);
            PipeBarrier<PIPE_ALL>();
        }
    }
private:
    TPipe pipe;
    TBuf<TPosition::VECCALC> inBfBuf, inF32Buf, accBuf;
    GlobalTensor<bfloat16_t> kGm;
    GlobalTensor<float> kmGm;
    int32_t BH, S, D;
};

// Kernel 2: Smooth-K + Per-block (64xD) Symmetric INT8 Quantization for Q and K
class SageQuantQkKernel {
public:
    __aicore__ inline void Init(GM_ADDR q, GM_ADDR k, GM_ADDR k_mean,
                                GM_ADDR q_i8, GM_ADDR k_i8, GM_ADDR s_q, GM_ADDR s_k,
                                int32_t BH, int32_t S, int32_t D) {
        this->BH = BH; this->S = S; this->D = D; this->NB = S / 64;
        qGm.SetGlobalBuffer((__gm__ bfloat16_t*)q, (int64_t)BH * S * D);
        kGm.SetGlobalBuffer((__gm__ bfloat16_t*)k, (int64_t)BH * S * D);
        kmGm.SetGlobalBuffer((__gm__ float*)k_mean, (int64_t)BH * D);
        qiGm.SetGlobalBuffer((__gm__ int8_t*)q_i8, (int64_t)BH * S * D);
        kiGm.SetGlobalBuffer((__gm__ int8_t*)k_i8, (int64_t)BH * S * D);
        sqGm.SetGlobalBuffer((__gm__ float*)s_q, (int64_t)BH * NB);
        skGm.SetGlobalBuffer((__gm__ float*)s_k, (int64_t)BH * NB);

        pipe.InitBuffer(inBfBuf, 64 * 128 * sizeof(bfloat16_t));  // 16KB
        pipe.InitBuffer(f32Buf,  64 * 128 * sizeof(float));       // 32KB
        pipe.InitBuffer(tmpBuf,  64 * 128 * sizeof(float));       // 32KB
        pipe.InitBuffer(i32Buf,  64 * 128 * sizeof(int32_t));     // 32KB
        pipe.InitBuffer(f16Buf,  64 * 128 * sizeof(half));        // 16KB
        pipe.InitBuffer(i8Buf,   64 * 128 * sizeof(int8_t));      // 8KB
        pipe.InitBuffer(kmBuf,   128 * sizeof(float));
        pipe.InitBuffer(redBuf,  128 * sizeof(float));
        pipe.InitBuffer(scBuf,   8 * sizeof(float));
    }

    __aicore__ inline float QuantBlock(
        LocalTensor<float>& f, LocalTensor<float>& tmp, LocalTensor<int32_t>& i32,
        LocalTensor<half>& h16, LocalTensor<int8_t>& outI8,
        LocalTensor<float>& red, LocalTensor<float>& sc, int32_t elems) {
        Abs(tmp, f, elems);
        PipeBarrier<PIPE_V>();
        for (int32_t stride = elems >> 1; stride >= 64; stride >>= 1) {
            Max(tmp, tmp, tmp[stride], stride);
            PipeBarrier<PIPE_V>();
        }
        WholeReduceMax(sc, tmp, 64, 1, 1, 1, 8);
        PipeBarrier<PIPE_ALL>();
        float amax = sc.GetValue(0);
        if (amax < 1e-7f) amax = 1e-7f;
        float scale = amax / 127.0f;
        float invScale = 127.0f / amax;

        Muls(f, f, invScale, elems);
        PipeBarrier<PIPE_V>();
        Mins(f, f, 127.0f, elems);
        PipeBarrier<PIPE_V>();
        Maxs(f, f, -127.0f, elems);
        PipeBarrier<PIPE_V>();
        // Exact FP32 -> round-to-nearest-even int32 -> exact float -> exact fp16 -> int8
        Cast(i32, f, RoundMode::CAST_RINT, elems);
        PipeBarrier<PIPE_V>();
        Cast(f, i32, RoundMode::CAST_NONE, elems);
        PipeBarrier<PIPE_V>();
        Cast(h16, f, RoundMode::CAST_NONE, elems);
        PipeBarrier<PIPE_V>();
        Cast(outI8, h16, RoundMode::CAST_RINT, elems);
        PipeBarrier<PIPE_ALL>();
        return scale;
    }

    __aicore__ inline void Process() {
        int32_t cid = GetBlockIdx();
        int32_t cnum = GetBlockNum();
        int32_t totalBlks = BH * NB;
        int32_t elems = 64 * D;

        LocalTensor<bfloat16_t> inBf = inBfBuf.Get<bfloat16_t>();
        LocalTensor<float> f = f32Buf.Get<float>();
        LocalTensor<float> tmp = tmpBuf.Get<float>();
        LocalTensor<int32_t> i32 = i32Buf.Get<int32_t>();
        LocalTensor<half> h16 = f16Buf.Get<half>();
        LocalTensor<int8_t> outI8 = i8Buf.Get<int8_t>();
        LocalTensor<float> km = kmBuf.Get<float>();
        LocalTensor<float> red = redBuf.Get<float>();
        LocalTensor<float> sc = scBuf.Get<float>();

        DataCopyExtParams cp1f{1, 4, 0, 0, 0};

        for (int32_t idx = cid; idx < totalBlks; idx += cnum) {
            int32_t bh = idx / NB;
            int32_t blk = idx % NB;
            int64_t tokOff = ((int64_t)bh * S + (int64_t)blk * 64) * D;

            // 1. Quantize Q block
            DataCopy(inBf, qGm[tokOff], elems);
            PipeBarrier<PIPE_ALL>();
            Cast(f, inBf, RoundMode::CAST_NONE, elems);
            PipeBarrier<PIPE_V>();
            float sq = QuantBlock(f, tmp, i32, h16, outI8, red, sc, elems);
            DataCopy(qiGm[tokOff], outI8, elems);
            sc.SetValue(0, sq);
            PipeBarrier<PIPE_ALL>();
            DataCopyPad(sqGm[idx], sc, cp1f);
            PipeBarrier<PIPE_ALL>();

            // 2. Smooth-K & Quantize K block
            DataCopy(km, kmGm[(int64_t)bh * D], D);
            DataCopy(inBf, kGm[tokOff], elems);
            PipeBarrier<PIPE_ALL>();
            Cast(f, inBf, RoundMode::CAST_NONE, elems);
            PipeBarrier<PIPE_V>();
            for (int32_t r = 0; r < 64; ++r) {
                Sub(f[r * D], f[r * D], km, D);
            }
            PipeBarrier<PIPE_V>();
            float sk = QuantBlock(f, tmp, i32, h16, outI8, red, sc, elems);
            DataCopy(kiGm[tokOff], outI8, elems);
            sc.SetValue(0, sk);
            PipeBarrier<PIPE_ALL>();
            DataCopyPad(skGm[idx], sc, cp1f);
            PipeBarrier<PIPE_ALL>();
        }
    }
private:
    TPipe pipe;
    TBuf<TPosition::VECCALC> inBfBuf, f32Buf, tmpBuf, i32Buf, f16Buf, i8Buf, kmBuf, redBuf, scBuf;
    GlobalTensor<bfloat16_t> qGm, kGm;
    GlobalTensor<float> kmGm, sqGm, skGm;
    GlobalTensor<int8_t> qiGm, kiGm;
    int32_t BH, S, D, NB;
};

// Kernel 3: Per-block Rescale (sm_scale * sq * sk) + FP32 Row Softmax -> P_bf16
class SageRescaleSoftmaxKernel {
public:
    __aicore__ inline void Init(GM_ADDR s_i32, GM_ADDR s_q, GM_ADDR s_k, GM_ADDR p_bf,
                                int32_t BH, int32_t S, float sm_scale) {
        this->BH = BH; this->S = S; this->NB = S / 64; this->sm_scale = sm_scale;
        sGm.SetGlobalBuffer((__gm__ int32_t*)s_i32, (int64_t)BH * S * S);
        sqGm.SetGlobalBuffer((__gm__ float*)s_q, (int64_t)BH * NB);
        skGm.SetGlobalBuffer((__gm__ float*)s_k, (int64_t)BH * NB);
        pGm.SetGlobalBuffer((__gm__ bfloat16_t*)p_bf, (int64_t)BH * S * S);

        pipe.InitBuffer(inI32Buf, 2048 * sizeof(int32_t));
        pipe.InitBuffer(rowF32Buf, 2048 * sizeof(float));
        pipe.InitBuffer(outBfBuf, 2048 * sizeof(bfloat16_t));
        pipe.InitBuffer(skBuf, 64 * sizeof(float));
        pipe.InitBuffer(sqBuf, 64 * sizeof(float));
        pipe.InitBuffer(redBuf, 128 * sizeof(float));
        pipe.InitBuffer(scBuf, 8 * sizeof(float));
    }

    __aicore__ inline void Process() {
        int32_t cid = GetBlockIdx();
        int32_t cnum = GetBlockNum();
        int32_t totalRows = BH * S;

        LocalTensor<int32_t> inI32 = inI32Buf.Get<int32_t>();
        LocalTensor<float> rowF = rowF32Buf.Get<float>();
        LocalTensor<bfloat16_t> outBf = outBfBuf.Get<bfloat16_t>();
        LocalTensor<float> skL = skBuf.Get<float>();
        LocalTensor<float> sqL = sqBuf.Get<float>();
        LocalTensor<float> redL = redBuf.Get<float>();
        LocalTensor<float> scL = scBuf.Get<float>();

        DataCopyPadExtParams<float> padF{false, 0, 0, 0.0f};
        DataCopyExtParams cpNb{1, (uint32_t)(NB * 4), 0, 0, 0};

        int32_t cachedBh = -1;
        for (int32_t r = cid; r < totalRows; r += cnum) {
            int32_t bh = r / S;
            int32_t row = r % S;
            int32_t qb = row / 64;

            if (bh != cachedBh) {
                DataCopyPad(sqL, sqGm[(int64_t)bh * NB], cpNb, padF);
                DataCopyPad(skL, skGm[(int64_t)bh * NB], cpNb, padF);
                PipeBarrier<PIPE_ALL>();
                cachedBh = bh;
            }
            float baseScale = sm_scale * sqL.GetValue(qb);

            int64_t rowOff = (int64_t)r * S;
            DataCopy(inI32, sGm[rowOff], S);
            PipeBarrier<PIPE_ALL>();
            Cast(rowF, inI32, RoundMode::CAST_NONE, S);
            PipeBarrier<PIPE_V>();

            for (int32_t kb = 0; kb < NB; ++kb) {
                float f = baseScale * skL.GetValue(kb);
                Muls(rowF[kb * 64], rowF[kb * 64], f, 64);
            }
            PipeBarrier<PIPE_V>();

            // Row max across S (NB repeats of 64; WholeReduceMax writes (val, idx) pairs at 2*i)
            WholeReduceMax(redL, rowF, 64, NB, 1, 1, 8);
            PipeBarrier<PIPE_ALL>();
            float rMax = redL.GetValue(0);
            for (int32_t kb = 1; kb < NB; ++kb) {
                float v = redL.GetValue(kb * 2);
                if (v > rMax) rMax = v;
            }

            Adds(rowF, rowF, -rMax, S);
            PipeBarrier<PIPE_V>();
            Exp(rowF, rowF, S);
            PipeBarrier<PIPE_V>();

            WholeReduceSum(redL, rowF, 64, NB, 1, 1, 8);
            PipeBarrier<PIPE_ALL>();
            float rSum = 0.0f;
            if (NB > 1) {
                WholeReduceSum(scL, redL, NB, 1, 1, 1, 8);
                PipeBarrier<PIPE_ALL>();
                rSum = scL.GetValue(0);
            } else {
                rSum = redL.GetValue(0);
            }
            float invSum = 1.0f / rSum;

            Muls(rowF, rowF, invSum, S);
            PipeBarrier<PIPE_V>();
            Cast(outBf, rowF, RoundMode::CAST_RINT, S);
            PipeBarrier<PIPE_ALL>();
            DataCopy(pGm[rowOff], outBf, S);
            PipeBarrier<PIPE_ALL>();
        }
    }
private:
    TPipe pipe;
    TBuf<TPosition::VECCALC> inI32Buf, rowF32Buf, outBfBuf, skBuf, sqBuf, redBuf, scBuf;
    GlobalTensor<int32_t> sGm;
    GlobalTensor<float> sqGm, skGm;
    GlobalTensor<bfloat16_t> pGm;
    int32_t BH, S, NB;
    float sm_scale;
};

extern "C" __global__ __aicore__ void sage_k_mean_kernel(
    GM_ADDR k, GM_ADDR k_mean, int32_t BH, int32_t S, int32_t D) {
    SageKMeanKernel op;
    op.Init(k, k_mean, BH, S, D);
    op.Process();
}

extern "C" __global__ __aicore__ void sage_quant_qk_kernel(
    GM_ADDR q, GM_ADDR k, GM_ADDR k_mean,
    GM_ADDR q_i8, GM_ADDR k_i8, GM_ADDR s_q, GM_ADDR s_k,
    int32_t BH, int32_t S, int32_t D) {
    SageQuantQkKernel op;
    op.Init(q, k, k_mean, q_i8, k_i8, s_q, s_k, BH, S, D);
    op.Process();
}

extern "C" __global__ __aicore__ void sage_rescale_softmax_kernel(
    GM_ADDR s_i32, GM_ADDR s_q, GM_ADDR s_k, GM_ADDR p_bf,
    int32_t BH, int32_t S, float sm_scale) {
    SageRescaleSoftmaxKernel op;
    op.Init(s_i32, s_q, s_k, p_bf, BH, S, sm_scale);
    op.Process();
}

void launch_sage_k_mean(uint32_t blk, void* stream, void* k, void* k_mean, int32_t BH, int32_t S, int32_t D) {
    sage_k_mean_kernel<<<blk, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(k), reinterpret_cast<uint8_t*>(k_mean), BH, S, D);
}
void launch_sage_quant_qk(uint32_t blk, void* stream, void* q, void* k, void* k_mean,
                          void* q_i8, void* k_i8, void* s_q, void* s_k, int32_t BH, int32_t S, int32_t D) {
    sage_quant_qk_kernel<<<blk, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(q), reinterpret_cast<uint8_t*>(k), reinterpret_cast<uint8_t*>(k_mean),
        reinterpret_cast<uint8_t*>(q_i8), reinterpret_cast<uint8_t*>(k_i8),
        reinterpret_cast<uint8_t*>(s_q), reinterpret_cast<uint8_t*>(s_k), BH, S, D);
}
void launch_sage_rescale_softmax(uint32_t blk, void* stream, void* s_i32, void* s_q, void* s_k, void* p_bf,
                                 int32_t BH, int32_t S, float sm_scale) {
    sage_rescale_softmax_kernel<<<blk, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(s_i32), reinterpret_cast<uint8_t*>(s_q),
        reinterpret_cast<uint8_t*>(s_k), reinterpret_cast<uint8_t*>(p_bf), BH, S, sm_scale);
}
VEC_EOF

cat << 'BIND_EOF' > csrc/binding.cpp
#include <pybind11/pybind11.h>
#include <torch/extension.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "lib/matmul/matmul_tiling.h"
#include <cstdint>
#include <unordered_map>

void launch_sage_k_mean(uint32_t blk, void* stream, void* k, void* k_mean, int32_t BH, int32_t S, int32_t D);
void launch_sage_quant_qk(uint32_t blk, void* stream, void* q, void* k, void* k_mean,
                          void* q_i8, void* k_i8, void* s_q, void* s_k, int32_t BH, int32_t S, int32_t D);
void launch_sage_int8_qk_cube(uint32_t blockDim, void* stream,
                              void* q_i8, void* k_i8, void* s_i32,
                              int32_t BH, int32_t S, int32_t D, int32_t tileM, int32_t tileN,
                              TCubeTiling* tiling);
void launch_sage_rescale_softmax(uint32_t blk, void* stream, void* s_i32, void* s_q, void* s_k, void* p_bf,
                                 int32_t BH, int32_t S, float sm_scale);
void launch_sage_bf16_pv_cube(uint32_t blockDim, void* stream,
                              void* p_bf, void* v_bf, void* o_bf,
                              int32_t BH, int32_t S, int32_t D, int32_t tileM, int32_t tileN,
                              TCubeTiling* tiling);

namespace {
struct Key3 {
    int32_t a, b, c;
    bool operator==(const Key3& o) const { return a == o.a && b == o.b && c == o.c; }
};
struct Key3Hash {
    size_t operator()(const Key3& k) const {
        return ((size_t)k.a * 1000003ULL) ^ ((size_t)k.b * 10007ULL) ^ (size_t)k.c;
    }
};
struct CachedTiling {
    TCubeTiling tiling;
    int32_t tileM, tileN;
};
std::unordered_map<Key3, CachedTiling, Key3Hash> g_qk_cache;
std::unordered_map<Key3, CachedTiling, Key3Hash> g_pv_cache;
} // namespace

torch::Tensor sage_int8_qk_block_attn_forward(
    torch::Tensor q, torch::Tensor k, torch::Tensor v, double sm_scale) {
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
    TORCH_CHECK(S >= 64 && S <= 2048 && (S % 64) == 0,
                "S must satisfy 64 <= S <= 2048 and S % 64 == 0, got ", S);
    TORCH_CHECK(D == 64 || D == 128, "D must be 64 or 128, got ", D);
    int32_t BH = B * H;
    int32_t NB = S / 64;

    auto opts_bf = q.options().dtype(at::ScalarType::BFloat16);
    auto opts_f32 = q.options().dtype(at::ScalarType::Float);
    auto opts_i8 = q.options().dtype(at::ScalarType::Char);
    auto opts_i32 = q.options().dtype(at::ScalarType::Int);

    auto k_mean = torch::empty({BH, D}, opts_f32);
    auto q_i8 = torch::empty({BH, S, D}, opts_i8);
    auto k_i8 = torch::empty({BH, S, D}, opts_i8);
    auto s_q = torch::empty({BH, NB}, opts_f32);
    auto s_k = torch::empty({BH, NB}, opts_f32);
    auto s_i32 = torch::empty({BH, S, S}, opts_i32);
    auto p_bf = torch::empty({BH, S, S}, opts_bf);
    auto out = torch::empty({B, H, S, D}, opts_bf);

    auto stream = c10_npu::getCurrentNPUStream().stream();

    // 1. K mean & Smooth-K + INT8 Quantization
    launch_sage_k_mean((uint32_t)std::min<int32_t>(BH, 40), stream, k.data_ptr(), k_mean.data_ptr(), BH, S, D);
    launch_sage_quant_qk((uint32_t)std::min<int32_t>(BH * NB, 40), stream,
                         q.data_ptr(), k.data_ptr(), k_mean.data_ptr(),
                         q_i8.data_ptr(), k_i8.data_ptr(), s_q.data_ptr(), s_k.data_ptr(), BH, S, D);

    // 2. INT8 x INT8 -> INT32 Cube Matmul (Q_i8 @ K_i8^T)
    Key3 qkKey{S, S, D};
    auto itQk = g_qk_cache.find(qkKey);
    if (itQk == g_qk_cache.end()) {
        int32_t tileM = std::min<int32_t>(S, 128);
        int32_t tileN = std::min<int32_t>(S, 128);
        auto plat = platform_ascendc::PlatformAscendCManager::GetInstance("Ascend910B3");
        if (plat == nullptr) {
            plat = platform_ascendc::PlatformAscendCManager::GetInstance();
        }
        TORCH_CHECK(plat != nullptr, "PlatformAscendCManager::GetInstance returned nullptr");
        matmul_tiling::MatmulApiTiling mmTiling(*plat);
        mmTiling.SetAType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, matmul_tiling::DataType::DT_INT8, false);
        mmTiling.SetBType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, matmul_tiling::DataType::DT_INT8, true);
        mmTiling.SetCType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, matmul_tiling::DataType::DT_INT32);
        mmTiling.SetBias(false);
        mmTiling.SetOrgShape(S, S, D);
        mmTiling.SetShape(tileM, tileN, D);
        mmTiling.SetBufferSpace(-1, -1, -1);
        CachedTiling ct{};
        int64_t ret = mmTiling.GetTiling(ct.tiling);
        TORCH_CHECK(ret != -1, "INT8 QK MatmulApiTiling failed");
        ct.tileM = tileM; ct.tileN = tileN;
        itQk = g_qk_cache.emplace(qkKey, ct).first;
    }
    int32_t qkTiles = BH * ((S + itQk->second.tileM - 1) / itQk->second.tileM) * ((S + itQk->second.tileN - 1) / itQk->second.tileN);
    launch_sage_int8_qk_cube((uint32_t)std::min<int32_t>(qkTiles, 20), stream,
                             q_i8.data_ptr(), k_i8.data_ptr(), s_i32.data_ptr(),
                             BH, S, D, itQk->second.tileM, itQk->second.tileN, &itQk->second.tiling);

    // 3. Per-block Rescale + FP32 Softmax -> P_bf16
    launch_sage_rescale_softmax((uint32_t)std::min<int32_t>(BH * S, 40), stream,
                                s_i32.data_ptr(), s_q.data_ptr(), s_k.data_ptr(), p_bf.data_ptr(),
                                BH, S, (float)sm_scale);

    // 4. BF16 x BF16 -> BF16 Cube Matmul (P @ V)
    Key3 pvKey{S, D, S};
    auto itPv = g_pv_cache.find(pvKey);
    if (itPv == g_pv_cache.end()) {
        int32_t tileM = std::min<int32_t>(S, 128);
        int32_t tileN = std::min<int32_t>(D, 128);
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
        mmTiling.SetOrgShape(S, D, S);
        mmTiling.SetShape(tileM, tileN, S);
        mmTiling.SetBufferSpace(-1, -1, -1);
        CachedTiling ct{};
        int64_t ret = mmTiling.GetTiling(ct.tiling);
        TORCH_CHECK(ret != -1, "BF16 PV MatmulApiTiling failed");
        ct.tileM = tileM; ct.tileN = tileN;
        itPv = g_pv_cache.emplace(pvKey, ct).first;
    }
    int32_t pvTiles = BH * ((S + itPv->second.tileM - 1) / itPv->second.tileM) * ((D + itPv->second.tileN - 1) / itPv->second.tileN);
    launch_sage_bf16_pv_cube((uint32_t)std::min<int32_t>(pvTiles, 20), stream,
                             p_bf.data_ptr(), v.data_ptr(), out.data_ptr(),
                             BH, S, D, itPv->second.tileM, itPv->second.tileN, &itPv->second.tiling);

    return out;
}

PYBIND11_MODULE(c2a_ext, m) {
    m.def("sage_int8_qk_block_attn_forward", &sage_int8_qk_block_attn_forward,
          "Ascend C SageAttention Smooth-K + INT8 Cube QK + Softmax + BF16 Cube PV");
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

def sage_int8_qk_block_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    sm_scale: float,
) -> torch.Tensor:
    return _ext().sage_int8_qk_block_attn_forward(q, k, v, float(sm_scale))
SOL_EOF

bash build.sh
python3 dev_bench.py
