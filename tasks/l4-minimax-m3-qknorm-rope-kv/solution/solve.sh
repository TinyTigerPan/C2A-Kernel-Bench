#!/usr/bin/env bash
set -euo pipefail
cd /workspace

cat << 'KERNEL_EOF' > csrc/kernel.cpp
#include "kernel_operator.h"
#include <cstdint>

using namespace AscendC;

class MiniMaxM3QKNormRopeKvOracle {
public:
    __aicore__ inline MiniMaxM3QKNormRopeKvOracle() {}
    __aicore__ inline void Init(
        GM_ADDR qkv, GM_ADDR q_nw, GM_ADDR k_nw, GM_ADDR iq_nw, GM_ADDR ik_nw,
        GM_ADDR cos_sin, GM_ADDR positions, GM_ADDR slot_map,
        GM_ADDR q_out, GM_ADDR index_q_out, GM_ADDR k_cache, GM_ADDR v_cache, GM_ADDR index_k_cache,
        int64_t M, int64_t n_q, int64_t n_kv, int64_t n_iq,
        int64_t rotary_dim, int64_t block_size, float eps) {
        int64_t totalH = n_q + 2 * n_kv + n_iq + 1;
        qkvGm.SetGlobalBuffer((__gm__ bfloat16_t*)qkv, M * totalH * 128);
        qNwGm.SetGlobalBuffer((__gm__ bfloat16_t*)q_nw, 128);
        kNwGm.SetGlobalBuffer((__gm__ bfloat16_t*)k_nw, 128);
        iqNwGm.SetGlobalBuffer((__gm__ bfloat16_t*)iq_nw, 128);
        ikNwGm.SetGlobalBuffer((__gm__ bfloat16_t*)ik_nw, 128);
        csGm.SetGlobalBuffer((__gm__ bfloat16_t*)cos_sin);
        posGm.SetGlobalBuffer((__gm__ int64_t*)positions, M);
        slotGm.SetGlobalBuffer((__gm__ int64_t*)slot_map, M);
        qOutGm.SetGlobalBuffer((__gm__ bfloat16_t*)q_out, M * n_q * 128);
        iqOutGm.SetGlobalBuffer((__gm__ bfloat16_t*)index_q_out, M * n_iq * 128);
        kCacheGm.SetGlobalBuffer((__gm__ bfloat16_t*)k_cache);
        vCacheGm.SetGlobalBuffer((__gm__ bfloat16_t*)v_cache);
        ikCacheGm.SetGlobalBuffer((__gm__ bfloat16_t*)index_k_cache);

        this->M = M;
        this->nQ = n_q;
        this->nKv = n_kv;
        this->nIq = n_iq;
        this->rotaryDim = rotary_dim;
        this->blockSize = block_size;
        this->eps = eps;

        pipe.InitBuffer(metaI64Buf, 8 * sizeof(int64_t));
        pipe.InitBuffer(qNwBuf, 128 * sizeof(float));
        pipe.InitBuffer(kNwBuf, 128 * sizeof(float));
        pipe.InitBuffer(iqNwBuf, 128 * sizeof(float));
        pipe.InitBuffer(ikNwBuf, 128 * sizeof(float));
        pipe.InitBuffer(csBfBuf, 128 * sizeof(bfloat16_t));
        pipe.InitBuffer(csF32Buf, 128 * sizeof(float));
        pipe.InitBuffer(headInBuf, 128 * sizeof(bfloat16_t));
        pipe.InitBuffer(headOutBuf, 128 * sizeof(bfloat16_t));
        pipe.InitBuffer(xF32Buf, 128 * sizeof(float));
        pipe.InitBuffer(tmpBuf0, 128 * sizeof(float));
        pipe.InitBuffer(tmpBuf1, 128 * sizeof(float));
        pipe.InitBuffer(o0Buf, 64 * sizeof(float));
        pipe.InitBuffer(o1Buf, 64 * sizeof(float));
        pipe.InitBuffer(workBuf, 128 * sizeof(float));
    }

    __aicore__ inline void normAndRope128(
        LocalTensor<bfloat16_t>& dstBf,
        LocalTensor<bfloat16_t>& srcBf,
        LocalTensor<float>& w1,
        LocalTensor<float>& csF,
        int32_t half) {
        LocalTensor<float> xf = xF32Buf.Get<float>();
        LocalTensor<float> t0 = tmpBuf0.Get<float>();
        LocalTensor<float> t1 = tmpBuf1.Get<float>();
        LocalTensor<float> o0 = o0Buf.Get<float>();
        LocalTensor<float> o1 = o1Buf.Get<float>();
        LocalTensor<float> work = workBuf.Get<float>();

        Cast(xf, srcBf, RoundMode::CAST_NONE, 128);
        PipeBarrier<PIPE_V>();
        Mul(t0, xf, xf, 128);
        PipeBarrier<PIPE_V>();
        ReduceSum<float>(t1, t0, work, 128);
        PipeBarrier<PIPE_ALL>();
        float meanSq = t1.GetValue(0) / 128.0f + eps;
        Duplicate(t0, meanSq, 8);
        PipeBarrier<PIPE_V>();
        Rsqrt(t1, t0, 8);
        PipeBarrier<PIPE_ALL>();
        float rsig = t1.GetValue(0);
        rsig = rsig * (1.5f - 0.5f * meanSq * rsig * rsig);

        Muls(xf, xf, rsig, 128);
        PipeBarrier<PIPE_V>();
        Mul(xf, xf, w1, 128);
        PipeBarrier<PIPE_V>();

        // Partial NeoX RoPE on [0, half) and [half, 2*half)
        Mul(t0, xf[0], csF[0], half);
        Mul(t1, xf[half], csF[half], half);
        PipeBarrier<PIPE_V>();
        Sub(o0, t0, t1, half);

        Mul(t0, xf[half], csF[0], half);
        Mul(t1, xf[0], csF[half], half);
        PipeBarrier<PIPE_V>();
        Add(o1, t0, t1, half);
        PipeBarrier<PIPE_V>();

        Adds(xf[0], o0, 0.0f, half);
        Adds(xf[half], o1, 0.0f, half);
        PipeBarrier<PIPE_V>();

        Cast(dstBf, xf, RoundMode::CAST_RINT, 128);
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void Process() {
        int64_t coreIdx = GetBlockIdx();
        int64_t coreNum = GetBlockNum();
        int64_t totalH = nQ + 2 * nKv + nIq + 1;
        int64_t rowStride = totalH * 128;
        int32_t rdim = static_cast<int32_t>(rotaryDim);
        int32_t half = rdim / 2;

        LocalTensor<int64_t> meta = metaI64Buf.Get<int64_t>();
        LocalTensor<float> qNw = qNwBuf.Get<float>();
        LocalTensor<float> kNw = kNwBuf.Get<float>();
        LocalTensor<float> iqNw = iqNwBuf.Get<float>();
        LocalTensor<float> ikNw = ikNwBuf.Get<float>();
        LocalTensor<bfloat16_t> csBf = csBfBuf.Get<bfloat16_t>();
        LocalTensor<float> csF = csF32Buf.Get<float>();
        LocalTensor<bfloat16_t> hIn = headInBuf.Get<bfloat16_t>();
        LocalTensor<bfloat16_t> hOut = headOutBuf.Get<bfloat16_t>();

        // Preload 4 Gemma norm weights (1 + w) once per core
        DataCopy(hIn, qNwGm[0], 128); PipeBarrier<PIPE_ALL>();
        Cast(qNw, hIn, RoundMode::CAST_NONE, 128); PipeBarrier<PIPE_V>();
        Adds(qNw, qNw, 1.0f, 128); PipeBarrier<PIPE_ALL>();

        DataCopy(hIn, kNwGm[0], 128); PipeBarrier<PIPE_ALL>();
        Cast(kNw, hIn, RoundMode::CAST_NONE, 128); PipeBarrier<PIPE_V>();
        Adds(kNw, kNw, 1.0f, 128); PipeBarrier<PIPE_ALL>();

        DataCopy(hIn, iqNwGm[0], 128); PipeBarrier<PIPE_ALL>();
        Cast(iqNw, hIn, RoundMode::CAST_NONE, 128); PipeBarrier<PIPE_V>();
        Adds(iqNw, iqNw, 1.0f, 128); PipeBarrier<PIPE_ALL>();

        DataCopy(hIn, ikNwGm[0], 128); PipeBarrier<PIPE_ALL>();
        Cast(ikNw, hIn, RoundMode::CAST_NONE, 128); PipeBarrier<PIPE_V>();
        Adds(ikNw, ikNw, 1.0f, 128); PipeBarrier<PIPE_ALL>();

        DataCopyExtParams i64Copy{1, static_cast<uint32_t>(sizeof(int64_t)), 0, 0, 0};
        DataCopyPadExtParams<int64_t> i64Pad{false, 0, 0, 0};

        for (int64_t t = coreIdx; t < M; t += coreNum) {
            DataCopyPad(meta, posGm[t], i64Copy, i64Pad);
            PipeBarrier<PIPE_ALL>();
            int64_t pos = meta.GetValue(0);
            DataCopyPad(meta, slotGm[t], i64Copy, i64Pad);
            DataCopy(csBf, csGm[pos * rotaryDim], rdim);
            PipeBarrier<PIPE_ALL>();
            int64_t slot = meta.GetValue(0);
            Cast(csF, csBf, RoundMode::CAST_NONE, rdim);
            PipeBarrier<PIPE_ALL>();

            int64_t rowBase = t * rowStride;

            // 1. Q heads
            for (int64_t h = 0; h < nQ; ++h) {
                DataCopy(hIn, qkvGm[rowBase + h * 128], 128);
                PipeBarrier<PIPE_ALL>();
                normAndRope128(hOut, hIn, qNw, csF, half);
                DataCopy(qOutGm[(t * nQ + h) * 128], hOut, 128);
                PipeBarrier<PIPE_ALL>();
            }

            // 2. index_Q heads
            int64_t iqBase = rowBase + (nQ + 2 * nKv) * 128;
            for (int64_t h = 0; h < nIq; ++h) {
                DataCopy(hIn, qkvGm[iqBase + h * 128], 128);
                PipeBarrier<PIPE_ALL>();
                normAndRope128(hOut, hIn, iqNw, csF, half);
                DataCopy(iqOutGm[(t * nIq + h) * 128], hOut, 128);
                PipeBarrier<PIPE_ALL>();
            }

            // 3. K, V, index_K scatter insert (if slot >= 0)
            if (slot >= 0) {
                int64_t blk = slot / blockSize;
                int64_t off = slot % blockSize;
                int64_t kBase = rowBase + nQ * 128;
                int64_t vBase = rowBase + (nQ + nKv) * 128;
                for (int64_t h = 0; h < nKv; ++h) {
                    int64_t cacheOff = ((blk * nKv + h) * blockSize + off) * 128;
                    DataCopy(hIn, qkvGm[kBase + h * 128], 128);
                    PipeBarrier<PIPE_ALL>();
                    normAndRope128(hOut, hIn, kNw, csF, half);
                    DataCopy(kCacheGm[cacheOff], hOut, 128);

                    DataCopy(hIn, qkvGm[vBase + h * 128], 128);
                    PipeBarrier<PIPE_ALL>();
                    DataCopy(vCacheGm[cacheOff], hIn, 128);
                    PipeBarrier<PIPE_ALL>();
                }
                int64_t ikOff = rowBase + (nQ + 2 * nKv + nIq) * 128;
                DataCopy(hIn, qkvGm[ikOff], 128);
                PipeBarrier<PIPE_ALL>();
                normAndRope128(hOut, hIn, ikNw, csF, half);
                DataCopy(ikCacheGm[(blk * blockSize + off) * 128], hOut, 128);
                PipeBarrier<PIPE_ALL>();
            }
        }
    }

private:
    TPipe pipe;
    TBuf<TPosition::VECCALC> metaI64Buf, qNwBuf, kNwBuf, iqNwBuf, ikNwBuf;
    TBuf<TPosition::VECCALC> csBfBuf, csF32Buf, headInBuf, headOutBuf;
    TBuf<TPosition::VECCALC> xF32Buf, tmpBuf0, tmpBuf1, o0Buf, o1Buf, workBuf;
    GlobalTensor<bfloat16_t> qkvGm, qNwGm, kNwGm, iqNwGm, ikNwGm, csGm;
    GlobalTensor<bfloat16_t> qOutGm, iqOutGm, kCacheGm, vCacheGm, ikCacheGm;
    GlobalTensor<int64_t> posGm, slotGm;
    int64_t M, nQ, nKv, nIq, rotaryDim, blockSize;
    float eps;
};

extern "C" __global__ __aicore__ void minimax_m3_qknorm_rope_kv_kernel(
    GM_ADDR qkv, GM_ADDR q_nw, GM_ADDR k_nw, GM_ADDR iq_nw, GM_ADDR ik_nw,
    GM_ADDR cos_sin, GM_ADDR positions, GM_ADDR slot_map,
    GM_ADDR q_out, GM_ADDR index_q_out, GM_ADDR k_cache, GM_ADDR v_cache, GM_ADDR index_k_cache,
    int64_t M, int64_t n_q, int64_t n_kv, int64_t n_iq,
    int64_t rotary_dim, int64_t block_size, float eps) {
    MiniMaxM3QKNormRopeKvOracle op;
    op.Init(qkv, q_nw, k_nw, iq_nw, ik_nw, cos_sin, positions, slot_map,
            q_out, index_q_out, k_cache, v_cache, index_k_cache,
            M, n_q, n_kv, n_iq, rotary_dim, block_size, eps);
    op.Process();
}

void launch_minimax_m3_qknorm_rope_kv(
    uint32_t blockDim, void* stream,
    void* qkv, void* q_nw, void* k_nw, void* iq_nw, void* ik_nw,
    void* cos_sin, void* positions, void* slot_map,
    void* q_out, void* index_q_out, void* k_cache, void* v_cache, void* index_k_cache,
    int64_t M, int64_t n_q, int64_t n_kv, int64_t n_iq,
    int64_t rotary_dim, int64_t block_size, float eps) {
    minimax_m3_qknorm_rope_kv_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(qkv), reinterpret_cast<uint8_t*>(q_nw),
        reinterpret_cast<uint8_t*>(k_nw), reinterpret_cast<uint8_t*>(iq_nw),
        reinterpret_cast<uint8_t*>(ik_nw), reinterpret_cast<uint8_t*>(cos_sin),
        reinterpret_cast<uint8_t*>(positions), reinterpret_cast<uint8_t*>(slot_map),
        reinterpret_cast<uint8_t*>(q_out), reinterpret_cast<uint8_t*>(index_q_out),
        reinterpret_cast<uint8_t*>(k_cache), reinterpret_cast<uint8_t*>(v_cache),
        reinterpret_cast<uint8_t*>(index_k_cache),
        M, n_q, n_kv, n_iq, rotary_dim, block_size, eps);
}
KERNEL_EOF

cat << 'SOL_EOF' > solution.py
import torch
import torch_npu
import c2a_ext

def minimax_m3_qknorm_rope_kv(
    qkv: torch.Tensor,
    q_norm_w: torch.Tensor,
    k_norm_w: torch.Tensor,
    iq_norm_w: torch.Tensor,
    ik_norm_w: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    slot_mapping: torch.Tensor,
    q_out: torch.Tensor,
    index_q_out: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    index_k_cache: torch.Tensor,
    n_q: int,
    n_kv: int,
    n_iq: int,
    rotary_dim: int,
    eps: float = 1e-6,
) -> None:
    if qkv.size(0) == 0:
        return
    c2a_ext.minimax_m3_qknorm_rope_kv(
        qkv, q_norm_w, k_norm_w, iq_norm_w, ik_norm_w,
        cos_sin_cache, positions, slot_mapping,
        q_out, index_q_out, k_cache, v_cache, index_k_cache,
        int(n_q), int(n_kv), int(n_iq), int(rotary_dim), float(eps),
    )
SOL_EOF

bash build.sh
python3 dev_bench.py
