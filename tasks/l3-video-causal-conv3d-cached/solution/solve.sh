#!/usr/bin/env bash
set -euo pipefail
cd /workspace
mkdir -p csrc

cat << 'MM_EOF' > csrc/matmul_kernel.cpp
#define ASCENDC_CUBE_ONLY
#include "kernel_operator.h"
#include "lib/matmul_intf.h"
#include <cstdint>

using namespace AscendC;

class Conv3dCubeGemm {
public:
    __aicore__ inline Conv3dCubeGemm() {}

    __aicore__ inline void Init(GM_ADDR a, GM_ADDR b, GM_ADDR c,
                                int32_t M, int32_t N, int32_t K,
                                int32_t tileM, int32_t tileN,
                                const TCubeTiling& tiling) {
        this->M = M; this->N = N; this->K = K;
        this->tileM = tileM; this->tileN = tileN;
        aGm.SetGlobalBuffer((__gm__ bfloat16_t*)a, (int64_t)M * K);
        bGm.SetGlobalBuffer((__gm__ bfloat16_t*)b, (int64_t)N * K);
        cGm.SetGlobalBuffer((__gm__ float*)c, (int64_t)M * N);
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
    using CType = matmul::MatmulType<TPosition::GM, CubeFormat::ND, float>;
    using BiasType = matmul::MatmulType<TPosition::GM, CubeFormat::ND, float>;
    matmul::Matmul<AType, BType, CType, BiasType> mm;
    TPipe pipe;
private:
    GlobalTensor<bfloat16_t> aGm, bGm;
    GlobalTensor<float> cGm;
    int32_t M, N, K, tileM, tileN;
};

extern "C" __global__ __aicore__ void conv3d_cube_gemm_kernel(
    GM_ADDR a, GM_ADDR b, GM_ADDR c,
    int32_t M, int32_t N, int32_t K, int32_t tileM, int32_t tileN,
    TCubeTiling tiling) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    Conv3dCubeGemm op;
    op.Init(a, b, c, M, N, K, tileM, tileN, tiling);
    op.Process();
}

void launch_conv3d_cube_gemm(uint32_t blockDim, void* stream,
                             void* a, void* b, void* c,
                             int32_t M, int32_t N, int32_t K, int32_t tileM, int32_t tileN,
                             TCubeTiling* tiling) {
    conv3d_cube_gemm_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(a), reinterpret_cast<uint8_t*>(b), reinterpret_cast<uint8_t*>(c),
        M, N, K, tileM, tileN, tiling);
}
MM_EOF

cat << 'VEC_EOF' > csrc/vec_kernel.cpp
#include "kernel_operator.h"
#include <cstdint>

using namespace AscendC;

// Kernel 1: Permute weight [C_out, C_in, 27] BF16 -> [C_out, 27, C_in] BF16
class PermuteWeightKernel {
public:
    __aicore__ inline void Init(GM_ADDR w_in, GM_ADDR w_out, int32_t Co, int32_t Ci) {
        this->Co = Co; this->Ci = Ci;
        inGm.SetGlobalBuffer((__gm__ bfloat16_t*)w_in, (int64_t)Co * Ci * 27);
        outGm.SetGlobalBuffer((__gm__ bfloat16_t*)w_out, (int64_t)Co * 27 * Ci);
        pipe.InitBuffer(inBuf, 32 * 32 * sizeof(bfloat16_t));
        pipe.InitBuffer(outBuf, 27 * 256 * sizeof(bfloat16_t));
    }
    __aicore__ inline void Process() {
        int32_t cid = GetBlockIdx();
        int32_t cnum = GetBlockNum();
        LocalTensor<bfloat16_t> inL = inBuf.Get<bfloat16_t>();
        LocalTensor<bfloat16_t> outL = outBuf.Get<bfloat16_t>();
        DataCopyPadExtParams<bfloat16_t> padB{false, 0, 0, static_cast<bfloat16_t>(0.0f)};
        DataCopyExtParams cpIn{1, 27 * 2, 0, 0, 0};
        for (int32_t co = cid; co < Co; co += cnum) {
            for (int32_t ci = 0; ci < Ci; ++ci) {
                DataCopyPad(inL, inGm[((int64_t)co * Ci + ci) * 27], cpIn, padB);
                PipeBarrier<PIPE_ALL>();
                for (int32_t k = 0; k < 27; ++k) {
                    outL.SetValue(k * Ci + ci, inL.GetValue(k));
                }
                PipeBarrier<PIPE_ALL>();
            }
            DataCopyExtParams cpOut{1, (uint32_t)(27 * Ci * 2), 0, 0, 0};
            DataCopyPad(outGm[(int64_t)co * 27 * Ci], outL, cpOut);
            PipeBarrier<PIPE_ALL>();
        }
    }
private:
    TPipe pipe;
    TBuf<TPosition::VECCALC> inBuf, outBuf;
    GlobalTensor<bfloat16_t> inGm, outGm;
    int32_t Co, Ci;
};

// Kernel 2: Cat t_cache [B, Ci, 2, H, W] + x [B, Ci, T, H, W] -> padded [B, T+2, H+2, W+2, Ci] BF16
class CatPadNcthwToNthwc {
public:
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR tc, GM_ADDR out,
                                int32_t B, int32_t Ci, int32_t T, int32_t H, int32_t W) {
        this->B = B; this->Ci = Ci; this->T = T; this->H = H; this->W = W;
        this->Tp = T + 2; this->Hp = H + 2; this->Wp = W + 2;
        xGm.SetGlobalBuffer((__gm__ bfloat16_t*)x, (int64_t)B * Ci * T * H * W);
        tcGm.SetGlobalBuffer((__gm__ bfloat16_t*)tc, (int64_t)B * Ci * 2 * H * W);
        outGm.SetGlobalBuffer((__gm__ bfloat16_t*)out, (int64_t)B * Tp * Hp * Wp * Ci);
        pipe.InitBuffer(inRowBuf, 64 * sizeof(bfloat16_t));
        pipe.InitBuffer(outRowBuf, 64 * 256 * sizeof(bfloat16_t)); // max (W+2)*Ci <= 34*128 = 4352 bf16
    }
    __aicore__ inline void Process() {
        int32_t cid = GetBlockIdx();
        int32_t cnum = GetBlockNum();
        int32_t totalRows = B * Tp * Hp;
        LocalTensor<bfloat16_t> inL = inRowBuf.Get<bfloat16_t>();
        LocalTensor<bfloat16_t> outL = outRowBuf.Get<bfloat16_t>();
        DataCopyPadExtParams<bfloat16_t> padB{false, 0, 0, static_cast<bfloat16_t>(0.0f)};
        DataCopyExtParams cpIn{1, (uint32_t)(W * 2), 0, 0, 0};
        DataCopyExtParams cpOut{1, (uint32_t)(Wp * Ci * 2), 0, 0, 0};
        bfloat16_t zeroBf = static_cast<bfloat16_t>(0.0f);
        int32_t rowElems = Wp * Ci;
        int32_t rowElemsAligned = ((rowElems + 15) / 16) * 16;

        for (int32_t r = cid; r < totalRows; r += cnum) {
            int32_t b = r / (Tp * Hp);
            int32_t rem = r % (Tp * Hp);
            int32_t tp = rem / Hp;
            int32_t hp = rem % Hp;

            Duplicate(outL, zeroBf, rowElemsAligned);
            PipeBarrier<PIPE_ALL>();

            if (hp >= 1 && hp <= H) {
                int32_t h = hp - 1;
                bool isCache = (tp < 2);
                int32_t tSrc = isCache ? tp : (tp - 2);
                int32_t tSpan = isCache ? 2 : T;
                for (int32_t ci = 0; ci < Ci; ++ci) {
                    int64_t off = (((int64_t)b * Ci + ci) * tSpan + tSrc) * H * W + (int64_t)h * W;
                    if (isCache) {
                        DataCopyPad(inL, tcGm[off], cpIn, padB);
                    } else {
                        DataCopyPad(inL, xGm[off], cpIn, padB);
                    }
                    PipeBarrier<PIPE_ALL>();
                    for (int32_t w = 0; w < W; ++w) {
                        outL.SetValue((w + 1) * Ci + ci, inL.GetValue(w));
                    }
                    PipeBarrier<PIPE_ALL>();
                }
            }
            DataCopyPad(outGm[(int64_t)r * Wp * Ci], outL, cpOut);
            PipeBarrier<PIPE_ALL>();
        }
    }
private:
    TPipe pipe;
    TBuf<TPosition::VECCALC> inRowBuf, outRowBuf;
    GlobalTensor<bfloat16_t> xGm, tcGm, outGm;
    int32_t B, Ci, T, H, W, Tp, Hp, Wp;
};

// Kernel 3: Im2col from padded [B, T+2, H+2, W+2, Ci] -> [B*T*H*W, 27*Ci] BF16
class Im2col3dKernel {
public:
    __aicore__ inline void Init(GM_ADDR xpad, GM_ADDR col,
                                int32_t B, int32_t Ci, int32_t T, int32_t H, int32_t W) {
        this->B = B; this->Ci = Ci; this->T = T; this->H = H; this->W = W;
        this->Tp = T + 2; this->Hp = H + 2; this->Wp = W + 2;
        xpadGm.SetGlobalBuffer((__gm__ bfloat16_t*)xpad, (int64_t)B * Tp * Hp * Wp * Ci);
        colGm.SetGlobalBuffer((__gm__ bfloat16_t*)col, (int64_t)B * T * H * W * 27 * Ci);
        pipe.InitBuffer(colBuf, 27 * 256 * sizeof(bfloat16_t));
    }
    __aicore__ inline void Process() {
        int32_t cid = GetBlockIdx();
        int32_t cnum = GetBlockNum();
        int32_t totalM = B * T * H * W;
        LocalTensor<bfloat16_t> colL = colBuf.Get<bfloat16_t>();
        int32_t K = 27 * Ci;
        DataCopyPadExtParams<bfloat16_t> padB{false, 0, 0, static_cast<bfloat16_t>(0.0f)};
        DataCopyExtParams cp3{1, (uint32_t)(3 * Ci * 2), 0, 0, 0};
        DataCopyExtParams cpK{1, (uint32_t)(K * 2), 0, 0, 0};

        for (int32_t m = cid; m < totalM; m += cnum) {
            int32_t b = m / (T * H * W);
            int32_t rem = m % (T * H * W);
            int32_t t = rem / (H * W);
            rem = rem % (H * W);
            int32_t h = rem / W;
            int32_t w = rem % W;

            int32_t kIdx = 0;
            for (int32_t kt = 0; kt < 3; ++kt) {
                for (int32_t kh = 0; kh < 3; ++kh) {
                    int64_t srcOff = ((((int64_t)b * Tp + (t + kt)) * Hp + (h + kh)) * Wp + w) * Ci;
                    // Copy 3 adjacent kw pixels (3 * Ci elements) in one DMA!
                    DataCopyPad(colL[kIdx * Ci], xpadGm[srcOff], cp3, padB);
                    kIdx += 3;
                }
            }
            PipeBarrier<PIPE_ALL>();
            DataCopyPad(colGm[(int64_t)m * K], colL, cpK);
            PipeBarrier<PIPE_ALL>();
        }
    }
private:
    TPipe pipe;
    TBuf<TPosition::VECCALC> colBuf;
    GlobalTensor<bfloat16_t> xpadGm, colGm;
    int32_t B, Ci, T, H, W, Tp, Hp, Wp;
};

// Kernel 4: Fused Bias + GroupNorm + SiLU + Transpose [B, THW, Co] FP32 -> [B, Co, THW] BF16
class BiasGnSiluKernel {
public:
    static constexpr int32_t TM = 64;
    __aicore__ inline void Init(GM_ADDR y, GM_ADDR bias, GM_ADDR gnw, GM_ADDR gnb, GM_ADDR out,
                                int32_t B, int32_t Co, int32_t THW, int32_t G, float eps) {
        this->B = B; this->Co = Co; this->THW = THW; this->G = G; this->Cg = Co / G; this->eps = eps;
        yGm.SetGlobalBuffer((__gm__ float*)y, (int64_t)B * THW * Co);
        bGm.SetGlobalBuffer((__gm__ bfloat16_t*)bias, Co);
        gwGm.SetGlobalBuffer((__gm__ bfloat16_t*)gnw, Co);
        gbGm.SetGlobalBuffer((__gm__ bfloat16_t*)gnb, Co);
        outGm.SetGlobalBuffer((__gm__ bfloat16_t*)out, (int64_t)B * Co * THW);

        pipe.InitBuffer(paramBfBuf, 64 * sizeof(bfloat16_t));
        pipe.InitBuffer(biasBuf, 64 * sizeof(float));
        pipe.InitBuffer(gwBuf, 64 * sizeof(float));
        pipe.InitBuffer(gbBuf, 64 * sizeof(float));
        pipe.InitBuffer(tileBuf, TM * 32 * sizeof(float));
        pipe.InitBuffer(chBuf, TM * sizeof(float));
        pipe.InitBuffer(tmpBuf, TM * sizeof(float));
        pipe.InitBuffer(outBfBuf, TM * sizeof(bfloat16_t));
        pipe.InitBuffer(scBuf, 16 * sizeof(float));
    }

    __aicore__ inline void Process() {
        int32_t cid = GetBlockIdx();
        int32_t cnum = GetBlockNum();
        int32_t totalBG = B * G;

        LocalTensor<bfloat16_t> pBf = paramBfBuf.Get<bfloat16_t>();
        LocalTensor<float> bL = biasBuf.Get<float>();
        LocalTensor<float> gwL = gwBuf.Get<float>();
        LocalTensor<float> gbL = gbBuf.Get<float>();
        LocalTensor<float> tileL = tileBuf.Get<float>();
        LocalTensor<float> chL = chBuf.Get<float>();
        LocalTensor<float> tmpL = tmpBuf.Get<float>();
        LocalTensor<bfloat16_t> outBf = outBfBuf.Get<bfloat16_t>();
        LocalTensor<float> scL = scBuf.Get<float>();

        DataCopyPadExtParams<bfloat16_t> padB{false, 0, 0, static_cast<bfloat16_t>(0.0f)};
        DataCopyPadExtParams<float> padF{false, 0, 0, 0.0f};
        int32_t cgAlign = ((Cg + 7) / 8) * 8;
        DataCopyExtParams cpP{1, (uint32_t)(Cg * 2), 0, 0, 0};

        for (int32_t bg = cid; bg < totalBG; bg += cnum) {
            int32_t b = bg / G;
            int32_t g = bg % G;
            int32_t cStart = g * Cg;

            DataCopyPad(pBf, bGm[cStart], cpP, padB);
            PipeBarrier<PIPE_ALL>();
            Cast(bL, pBf, RoundMode::CAST_NONE, cgAlign);
            PipeBarrier<PIPE_ALL>();

            DataCopyPad(pBf, gwGm[cStart], cpP, padB);
            PipeBarrier<PIPE_ALL>();
            Cast(gwL, pBf, RoundMode::CAST_NONE, cgAlign);
            PipeBarrier<PIPE_ALL>();

            DataCopyPad(pBf, gbGm[cStart], cpP, padB);
            PipeBarrier<PIPE_ALL>();
            Cast(gbL, pBf, RoundMode::CAST_NONE, cgAlign);
            PipeBarrier<PIPE_ALL>();

            // Pass 1: mean and var over (THW, Cg)
            float sumAll = 0.0f;
            float sumSqAll = 0.0f;
            for (int32_t m0 = 0; m0 < THW; m0 += TM) {
                int32_t curM = (THW - m0) < TM ? (THW - m0) : TM;
                DataCopyExtParams cpTile{
                    (uint16_t)curM, (uint32_t)(Cg * 4),
                    (uint32_t)((Co - Cg) * 4), 0, 0
                };
                DataCopyPad(tileL, yGm[((int64_t)b * THW + m0) * Co + cStart], cpTile, padF);
                PipeBarrier<PIPE_ALL>();
                // Each row in tileL has stride cgAlign floats
                for (int32_t c = 0; c < Cg; ++c) {
                    float bv = bL.GetValue(c);
                    for (int32_t m = 0; m < curM; ++m) {
                        chL.SetValue(m, tileL.GetValue(m * cgAlign + c) + bv);
                    }
                    PipeBarrier<PIPE_ALL>();
                    // Sum and sum-of-squares via scalar/vector reduce
                    int32_t curAlign = ((curM + 7) / 8) * 8;
                    for (int32_t m = curM; m < curAlign; ++m) chL.SetValue(m, 0.0f);
                    PipeBarrier<PIPE_ALL>();
                    WholeReduceSum(scL, chL, curAlign, 1, 1, 1, 8);
                    PipeBarrier<PIPE_ALL>();
                    sumAll += scL.GetValue(0);
                    Mul(tmpL, chL, chL, curAlign);
                    PipeBarrier<PIPE_V>();
                    WholeReduceSum(scL, tmpL, curAlign, 1, 1, 1, 8);
                    PipeBarrier<PIPE_ALL>();
                    sumSqAll += scL.GetValue(0);
                }
            }

            float invN = 1.0f / static_cast<float>((int64_t)THW * Cg);
            float mean = sumAll * invN;
            float var = sumSqAll * invN - mean * mean;
            if (var < 0.0f) var = 0.0f;
            float ve = var + eps;
            Duplicate(scL, ve, 8);
            PipeBarrier<PIPE_V>();
            Rsqrt(scL, scL, 8);
            PipeBarrier<PIPE_ALL>();
            float rstd = scL.GetValue(0);
            rstd = rstd * (1.5f - 0.5f * ve * rstd * rstd);

            // Pass 2: Normalize + SiLU + Cast BF16 + Contiguous Store [B, Co, THW]
            for (int32_t m0 = 0; m0 < THW; m0 += TM) {
                int32_t curM = (THW - m0) < TM ? (THW - m0) : TM;
                int32_t curAlign = ((curM + 7) / 8) * 8;
                DataCopyExtParams cpTile{
                    (uint16_t)curM, (uint32_t)(Cg * 4),
                    (uint32_t)((Co - Cg) * 4), 0, 0
                };
                DataCopyPad(tileL, yGm[((int64_t)b * THW + m0) * Co + cStart], cpTile, padF);
                PipeBarrier<PIPE_ALL>();

                for (int32_t c = 0; c < Cg; ++c) {
                    float bv = bL.GetValue(c);
                    float wv = gwL.GetValue(c) * rstd;
                    float shift = gbL.GetValue(c) + (bv - mean) * wv;
                    for (int32_t m = 0; m < curM; ++m) {
                        chL.SetValue(m, tileL.GetValue(m * cgAlign + c) * wv + shift);
                    }
                    for (int32_t m = curM; m < curAlign; ++m) chL.SetValue(m, 0.0f);
                    PipeBarrier<PIPE_ALL>();
                    // SiLU(x) = x / (1 + exp(-x))
                    Muls(tmpL, chL, -1.0f, curAlign);
                    PipeBarrier<PIPE_V>();
                    Exp(tmpL, tmpL, curAlign);
                    PipeBarrier<PIPE_V>();
                    Adds(tmpL, tmpL, 1.0f, curAlign);
                    PipeBarrier<PIPE_V>();
                    Div(chL, chL, tmpL, curAlign);
                    PipeBarrier<PIPE_V>();
                    Cast(outBf, chL, RoundMode::CAST_RINT, curAlign);
                    PipeBarrier<PIPE_ALL>();
                    DataCopyExtParams cpOut{1, (uint32_t)(curM * 2), 0, 0, 0};
                    DataCopyPad(outGm[((int64_t)b * Co + (cStart + c)) * THW + m0], outBf, cpOut);
                    PipeBarrier<PIPE_ALL>();
                }
            }
        }
    }

private:
    TPipe pipe;
    TBuf<TPosition::VECCALC> paramBfBuf, biasBuf, gwBuf, gbBuf, tileBuf, chBuf, tmpBuf, outBfBuf, scBuf;
    GlobalTensor<float> yGm;
    GlobalTensor<bfloat16_t> bGm, gwGm, gbGm, outGm;
    int32_t B, Co, THW, G, Cg;
    float eps;
};

extern "C" __global__ __aicore__ void permute_weight_kernel(GM_ADDR w_in, GM_ADDR w_out, int32_t Co, int32_t Ci) {
    PermuteWeightKernel op;
    op.Init(w_in, w_out, Co, Ci);
    op.Process();
}

extern "C" __global__ __aicore__ void cat_pad_ncthw_to_nthwc_kernel(
    GM_ADDR x, GM_ADDR tc, GM_ADDR out, int32_t B, int32_t Ci, int32_t T, int32_t H, int32_t W) {
    CatPadNcthwToNthwc op;
    op.Init(x, tc, out, B, Ci, T, H, W);
    op.Process();
}

extern "C" __global__ __aicore__ void im2col_3d_kernel(
    GM_ADDR xpad, GM_ADDR col, int32_t B, int32_t Ci, int32_t T, int32_t H, int32_t W) {
    Im2col3dKernel op;
    op.Init(xpad, col, B, Ci, T, H, W);
    op.Process();
}

extern "C" __global__ __aicore__ void bias_gn_silu_kernel(
    GM_ADDR y, GM_ADDR bias, GM_ADDR gnw, GM_ADDR gnb, GM_ADDR out,
    int32_t B, int32_t Co, int32_t THW, int32_t G, float eps) {
    BiasGnSiluKernel op;
    op.Init(y, bias, gnw, gnb, out, B, Co, THW, G, eps);
    op.Process();
}

void launch_permute_weight(uint32_t blk, void* stream, void* w_in, void* w_out, int32_t Co, int32_t Ci) {
    permute_weight_kernel<<<blk, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(w_in), reinterpret_cast<uint8_t*>(w_out), Co, Ci);
}
void launch_cat_pad(uint32_t blk, void* stream, void* x, void* tc, void* out,
                    int32_t B, int32_t Ci, int32_t T, int32_t H, int32_t W) {
    cat_pad_ncthw_to_nthwc_kernel<<<blk, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(x), reinterpret_cast<uint8_t*>(tc), reinterpret_cast<uint8_t*>(out),
        B, Ci, T, H, W);
}
void launch_im2col_3d(uint32_t blk, void* stream, void* xpad, void* col,
                      int32_t B, int32_t Ci, int32_t T, int32_t H, int32_t W) {
    im2col_3d_kernel<<<blk, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(xpad), reinterpret_cast<uint8_t*>(col),
        B, Ci, T, H, W);
}
void launch_bias_gn_silu(uint32_t blk, void* stream, void* y, void* bias, void* gnw, void* gnb, void* out,
                         int32_t B, int32_t Co, int32_t THW, int32_t G, float eps) {
    bias_gn_silu_kernel<<<blk, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(y), reinterpret_cast<uint8_t*>(bias),
        reinterpret_cast<uint8_t*>(gnw), reinterpret_cast<uint8_t*>(gnb),
        reinterpret_cast<uint8_t*>(out), B, Co, THW, G, eps);
}
VEC_EOF

cat << 'BIND_EOF' > csrc/binding.cpp
#include <pybind11/pybind11.h>
#include <torch/extension.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "lib/matmul/matmul_tiling.h"
#include <cstdint>
#include <unordered_map>

void launch_permute_weight(uint32_t blk, void* stream, void* w_in, void* w_out, int32_t Co, int32_t Ci);
void launch_cat_pad(uint32_t blk, void* stream, void* x, void* tc, void* out,
                    int32_t B, int32_t Ci, int32_t T, int32_t H, int32_t W);
void launch_im2col_3d(uint32_t blk, void* stream, void* xpad, void* col,
                      int32_t B, int32_t Ci, int32_t T, int32_t H, int32_t W);
void launch_conv3d_cube_gemm(uint32_t blockDim, void* stream,
                             void* a, void* b, void* c,
                             int32_t M, int32_t N, int32_t K, int32_t tileM, int32_t tileN,
                             TCubeTiling* tiling);
void launch_bias_gn_silu(uint32_t blk, void* stream, void* y, void* bias, void* gnw, void* gnb, void* out,
                         int32_t B, int32_t Co, int32_t THW, int32_t G, float eps);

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

torch::Tensor video_causal_conv3d_cached_forward(
    torch::Tensor x, torch::Tensor t_cache,
    torch::Tensor weight, torch::Tensor bias,
    torch::Tensor gn_weight, torch::Tensor gn_bias,
    int64_t num_groups, double eps) {
    x = x.contiguous();
    t_cache = t_cache.contiguous();
    weight = weight.contiguous();
    bias = bias.contiguous();
    gn_weight = gn_weight.contiguous();
    gn_bias = gn_bias.contiguous();

    int32_t B = (int32_t)x.size(0);
    int32_t Ci = (int32_t)x.size(1);
    int32_t T = (int32_t)x.size(2);
    int32_t H = (int32_t)x.size(3);
    int32_t W = (int32_t)x.size(4);
    int32_t Co = (int32_t)weight.size(0);
    int32_t G = (int32_t)num_groups;
    int32_t THW = T * H * W;
    int32_t M = B * THW;
    int32_t K = 27 * Ci;

    auto opts_bf = x.options().dtype(at::ScalarType::BFloat16);
    auto opts_f32 = x.options().dtype(at::ScalarType::Float);
    auto w_perm = torch::empty({Co, K}, opts_bf);
    auto x_pad = torch::empty({B, T + 2, H + 2, W + 2, Ci}, opts_bf);
    auto col = torch::empty({M, K}, opts_bf);
    auto y_f32 = torch::empty({M, Co}, opts_f32);
    auto out = torch::empty({B, Co, T, H, W}, opts_bf);

    auto stream = c10_npu::getCurrentNPUStream().stream();

    uint32_t blkW = (uint32_t)std::min<int32_t>(Co, 40);
    launch_permute_weight(blkW, stream, weight.data_ptr(), w_perm.data_ptr(), Co, Ci);

    uint32_t blkPad = (uint32_t)std::min<int32_t>(B * (T + 2) * (H + 2), 40);
    launch_cat_pad(blkPad, stream, x.data_ptr(), t_cache.data_ptr(), x_pad.data_ptr(), B, Ci, T, H, W);

    uint32_t blkCol = (uint32_t)std::min<int32_t>(M, 40);
    launch_im2col_3d(blkCol, stream, x_pad.data_ptr(), col.data_ptr(), B, Ci, T, H, W);

    TilingKey key{M, Co, K};
    auto it = g_tiling_cache.find(key);
    if (it == g_tiling_cache.end()) {
        int32_t tileM = std::min<int32_t>(M, 128);
        int32_t tileN = std::min<int32_t>(Co, 128);
        auto ascendcPlatform = platform_ascendc::PlatformAscendCManager::GetInstance("Ascend910B3");
        matmul_tiling::MatmulApiTiling mmTiling(*ascendcPlatform);
        mmTiling.SetAType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, matmul_tiling::DataType::DT_BF16, false);
        mmTiling.SetBType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, matmul_tiling::DataType::DT_BF16, true);
        mmTiling.SetCType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, matmul_tiling::DataType::DT_FLOAT);
        mmTiling.SetBias(false);
        mmTiling.SetOrgShape(M, Co, K);
        mmTiling.SetShape(tileM, tileN, K);
        mmTiling.SetBufferSpace(-1, -1, -1);
        CachedTiling ct{};
        int64_t ret = mmTiling.GetTiling(ct.tiling);
        TORCH_CHECK(ret != -1, "MatmulApiTiling GetTiling failed");
        ct.tileM = tileM;
        ct.tileN = tileN;
        int32_t totalTiles = ((M + tileM - 1) / tileM) * ((Co + tileN - 1) / tileN);
        ct.blockDim = (uint32_t)std::min<int32_t>(totalTiles, 20);
        it = g_tiling_cache.emplace(key, ct).first;
    }

    launch_conv3d_cube_gemm(it->second.blockDim, stream,
                            col.data_ptr(), w_perm.data_ptr(), y_f32.data_ptr(),
                            M, Co, K, it->second.tileM, it->second.tileN, &it->second.tiling);

    uint32_t blkGn = (uint32_t)std::min<int32_t>(B * G, 40);
    launch_bias_gn_silu(blkGn, stream,
                        y_f32.data_ptr(), bias.data_ptr(), gn_weight.data_ptr(), gn_bias.data_ptr(), out.data_ptr(),
                        B, Co, THW, G, (float)eps);

    return out;
}

PYBIND11_MODULE(c2a_ext, m) {
    m.def("video_causal_conv3d_cached_forward", &video_causal_conv3d_cached_forward,
          "Ascend C Wan2.1 Causal Conv3D Cached + GroupNorm + SiLU");
}
BIND_EOF

cat << 'SOL_EOF' > solution.py
import torch
import torch_npu  # noqa: F401
import c2a_ext

def video_causal_conv3d_cached(
    x: torch.Tensor,
    t_cache: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    gn_weight: torch.Tensor,
    gn_bias: torch.Tensor,
    num_groups: int,
    eps: float = 1e-6,
) -> torch.Tensor:
    return c2a_ext.video_causal_conv3d_cached_forward(
        x, t_cache, weight, bias, gn_weight, gn_bias, int(num_groups), float(eps)
    )
SOL_EOF

bash build.sh
python3 dev_bench.py
