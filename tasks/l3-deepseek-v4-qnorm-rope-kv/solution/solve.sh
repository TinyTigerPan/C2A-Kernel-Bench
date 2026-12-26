#!/usr/bin/env bash
set -euo pipefail
cd /workspace

cat << 'KERNEL_EOF' > csrc/kernel.cpp
#include "kernel_operator.h"
#include <cstdint>

using namespace AscendC;

// Clean per-(token, head_slot) Ascend C Oracle baseline for DeepSeek-V4 QNorm + RoPE + KV Insert.
// Leaves clear optimization headroom (token-level cos/sin caching across H=128 heads,
// multi-head DMA batching, vectorized GPT-J RoPE, double-buffered MTE2/V/MTE3).
constexpr int32_t HEAD_DIM = 512;
constexpr int32_t NOPE_DIM = 448;
constexpr int32_t ROPE_DIM = 64;

class DeepseekV4QNormRopeKvOracle {
public:
    __aicore__ inline DeepseekV4QNormRopeKvOracle() {}

    __aicore__ inline void Init(
        GM_ADDR q, GM_ADDR kv, GM_ADDR k_cache,
        GM_ADDR slot_mapping, GM_ADDR position_ids, GM_ADDR cos_sin_cache,
        int64_t N, int64_t N_insert, int64_t H, int64_t cache_block_size,
        int64_t num_blocks, int64_t max_pos,
        int32_t apply_q_norm, float eps) {
        this->N = N;
        this->N_ins = N_insert;
        this->H = H;
        this->bs = cache_block_size;
        this->applyQNorm = apply_q_norm;
        this->eps = eps;

        qGm.SetGlobalBuffer((__gm__ bfloat16_t*)q, N * H * HEAD_DIM);
        kvGm.SetGlobalBuffer((__gm__ bfloat16_t*)kv, N * HEAD_DIM);
        kcGm.SetGlobalBuffer((__gm__ bfloat16_t*)k_cache, num_blocks * cache_block_size * HEAD_DIM);
        if (N_insert > 0) {
            smGm.SetGlobalBuffer((__gm__ int64_t*)slot_mapping, N_insert);
        }
        posGm.SetGlobalBuffer((__gm__ int64_t*)position_ids, N);
        csGm.SetGlobalBuffer((__gm__ float*)cos_sin_cache, max_pos * ROPE_DIM);

        pipe.InitBuffer(bfInBuf, HEAD_DIM * sizeof(bfloat16_t));
        pipe.InitBuffer(bfOutBuf, HEAD_DIM * sizeof(bfloat16_t));
        pipe.InitBuffer(fBuf, HEAD_DIM * sizeof(float));
        pipe.InitBuffer(tmpBuf, HEAD_DIM * sizeof(float));
        pipe.InitBuffer(workBuf, HEAD_DIM * sizeof(float));
        pipe.InitBuffer(redBuf, 16 * sizeof(float));
        pipe.InitBuffer(csBuf, ROPE_DIM * sizeof(float));
        pipe.InitBuffer(i64Buf, 8 * sizeof(int64_t));
    }

    __aicore__ inline void Process() {
        int64_t coreIdx = GetBlockIdx();
        int64_t coreNum = GetBlockNum();
        int64_t slotsPerTok = H + 1;
        int64_t totalSlots = N * slotsPerTok;

        LocalTensor<bfloat16_t> bfIn = bfInBuf.Get<bfloat16_t>();
        LocalTensor<bfloat16_t> bfOut = bfOutBuf.Get<bfloat16_t>();
        LocalTensor<float> fT = fBuf.Get<float>();
        LocalTensor<float> tmp = tmpBuf.Get<float>();
        LocalTensor<float> work = workBuf.Get<float>();
        LocalTensor<float> red = redBuf.Get<float>();
        LocalTensor<float> cs = csBuf.Get<float>();
        LocalTensor<int64_t> i64T = i64Buf.Get<int64_t>();

        DataCopyExtParams i64Cp{1, static_cast<uint32_t>(sizeof(int64_t)), 0, 0, 0};
        DataCopyPadExtParams<int64_t> i64Pp{false, 0, 0, 0};

        for (int64_t gid = coreIdx; gid < totalSlots; gid += coreNum) {
            int64_t tok = gid / slotsPerTok;
            int64_t slot = gid % slotsPerTok;
            bool isKV = (slot == H);
            if (isKV && tok >= N_ins) continue;

            int64_t cacheSlot = -1;
            if (isKV) {
                DataCopyPad(i64T, smGm[tok], i64Cp, i64Pp);
                PipeBarrier<PIPE_ALL>();
                cacheSlot = i64T.GetValue(0);
                if (cacheSlot < 0) continue;
            }

            DataCopyPad(i64T, posGm[tok], i64Cp, i64Pp);
            PipeBarrier<PIPE_ALL>();
            int64_t pos = i64T.GetValue(0);

            DataCopy(cs, csGm[pos * ROPE_DIM], ROPE_DIM);
            if (isKV) {
                DataCopy(bfIn, kvGm[tok * HEAD_DIM], HEAD_DIM);
            } else {
                DataCopy(bfIn, qGm[(tok * H + slot) * HEAD_DIM], HEAD_DIM);
            }
            PipeBarrier<PIPE_ALL>();

            Cast(fT, bfIn, RoundMode::CAST_NONE, HEAD_DIM);
            PipeBarrier<PIPE_V>();

            if (!isKV && applyQNorm) {
                Mul(tmp, fT, fT, HEAD_DIM);
                PipeBarrier<PIPE_V>();
                ReduceSum<float>(red, tmp, work, HEAD_DIM);
                PipeBarrier<PIPE_ALL>();
                float meanSq = red.GetValue(0) / static_cast<float>(HEAD_DIM) + eps;
                Duplicate(tmp, meanSq, 8);
                PipeBarrier<PIPE_V>();
                Rsqrt(red, tmp, 8);
                PipeBarrier<PIPE_ALL>();
                float rstd = red.GetValue(0);
                rstd = rstd * (1.5f - 0.5f * meanSq * rstd * rstd);
                PipeBarrier<PIPE_V>();
                Muls(fT, fT, rstd, HEAD_DIM);
                PipeBarrier<PIPE_ALL>();
            }

            PipeBarrier<PIPE_ALL>();
            for (int32_t p = 0; p < 32; ++p) {
                float c = cs.GetValue(p);
                float s = cs.GetValue(32 + p);
                float xe = fT.GetValue(NOPE_DIM + 2 * p);
                float xo = fT.GetValue(NOPE_DIM + 2 * p + 1);
                fT.SetValue(NOPE_DIM + 2 * p, xe * c - xo * s);
                fT.SetValue(NOPE_DIM + 2 * p + 1, xe * s + xo * c);
            }
            PipeBarrier<PIPE_ALL>();

            Cast(bfOut, fT, RoundMode::CAST_RINT, HEAD_DIM);
            PipeBarrier<PIPE_ALL>();
            if (isKV) {
                int64_t blk = cacheSlot / bs;
                int64_t off = cacheSlot % bs;
                DataCopy(kcGm[(blk * bs + off) * HEAD_DIM], bfOut, HEAD_DIM);
            } else {
                DataCopy(qGm[(tok * H + slot) * HEAD_DIM], bfOut, HEAD_DIM);
            }
            PipeBarrier<PIPE_ALL>();
        }
    }

private:
    TPipe pipe;
    TBuf<TPosition::VECCALC> bfInBuf, bfOutBuf, fBuf, tmpBuf, workBuf, redBuf, csBuf, i64Buf;
    GlobalTensor<bfloat16_t> qGm, kvGm, kcGm;
    GlobalTensor<int64_t> smGm, posGm;
    GlobalTensor<float> csGm;
    int64_t N, N_ins, H, bs;
    int32_t applyQNorm;
    float eps;
};

extern "C" __global__ __aicore__ void deepseek_v4_qnorm_rope_kv_kernel(
    GM_ADDR q, GM_ADDR kv, GM_ADDR k_cache,
    GM_ADDR slot_mapping, GM_ADDR position_ids, GM_ADDR cos_sin_cache,
    int64_t N, int64_t N_insert, int64_t H, int64_t cache_block_size,
    int64_t num_blocks, int64_t max_pos,
    int32_t apply_q_norm, float eps) {
    DeepseekV4QNormRopeKvOracle op;
    op.Init(q, kv, k_cache, slot_mapping, position_ids, cos_sin_cache,
            N, N_insert, H, cache_block_size, num_blocks, max_pos, apply_q_norm, eps);
    op.Process();
}

void launch_deepseek_v4_qnorm_rope_kv(
    uint32_t blockDim, void* stream,
    void* q, void* kv, void* k_cache,
    void* slot_mapping, void* position_ids, void* cos_sin_cache,
    int64_t N, int64_t N_insert, int64_t H, int64_t cache_block_size,
    int64_t num_blocks, int64_t max_pos,
    int32_t apply_q_norm, float eps) {
    deepseek_v4_qnorm_rope_kv_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(q), reinterpret_cast<uint8_t*>(kv),
        reinterpret_cast<uint8_t*>(k_cache), reinterpret_cast<uint8_t*>(slot_mapping),
        reinterpret_cast<uint8_t*>(position_ids), reinterpret_cast<uint8_t*>(cos_sin_cache),
        N, N_insert, H, cache_block_size, num_blocks, max_pos, apply_q_norm, eps);
}
KERNEL_EOF

cat << 'SOL_EOF' > solution.py
import torch
import torch_npu
import c2a_ext

def deepseek_v4_qnorm_rope_kv(
    q: torch.Tensor,
    kv: torch.Tensor,
    k_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    position_ids: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    eps: float = 1e-6,
    cache_block_size: int = 64,
    apply_q_norm: bool = True,
) -> None:
    if q.size(0) == 0:
        return
    c2a_ext.deepseek_v4_qnorm_rope_kv(
        q, kv, k_cache, slot_mapping, position_ids, cos_sin_cache,
        float(eps), int(cache_block_size), bool(apply_q_norm),
    )
SOL_EOF

bash build.sh
python3 dev_bench.py
