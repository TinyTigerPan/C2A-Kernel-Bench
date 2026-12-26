#!/usr/bin/env bash
set -euo pipefail
cd /workspace

cat << 'KERNEL_EOF' > csrc/kernel.cpp
#include "kernel_operator.h"
#include <cstdint>

using namespace AscendC;

constexpr int32_t TILE = 2048;
constexpr int32_t BM_WORDS = TILE / 32; // 64 uint32 words = 256 bytes

__aicore__ inline void kahan_add(float& sum, float& comp, float val) {
    float y = val - comp;
    float t = sum + y;
    comp = (t - sum) - y;
    sum = t;
}

class FsmBitmaskTopPKernel {
public:
    __aicore__ inline FsmBitmaskTopPKernel() {}
    __aicore__ inline void Init(
        GM_ADDR logits, GM_ADDR bitmask, GM_ADDR probs,
        int32_t B, int32_t V, int32_t bm_stride,
        float top_p, float inv_temp) {
        lGm.SetGlobalBuffer((__gm__ float*)logits, (uint64_t)B * V);
        bmGm.SetGlobalBuffer((__gm__ uint32_t*)bitmask, (uint64_t)B * bm_stride);
        pGm.SetGlobalBuffer((__gm__ float*)probs, (uint64_t)B * V);

        this->B = B;
        this->V = V;
        this->bm_stride = bm_stride;
        this->top_p = top_p;
        this->inv_temp = inv_temp;

        pipe.InitBuffer(lBuf, TILE * sizeof(float));       // 8 KB
        pipe.InitBuffer(tmpBuf, TILE * sizeof(float));     // 8 KB
        pipe.InitBuffer(zeroBuf, TILE * sizeof(float));    // 8 KB
        pipe.InitBuffer(negBuf, TILE * sizeof(float));     // 8 KB
        pipe.InitBuffer(bmBuf, BM_WORDS * sizeof(uint32_t)); // 256 B
        pipe.InitBuffer(cmpLoBuf, (TILE / 8));             // 256 B
        pipe.InitBuffer(cmpHiBuf, (TILE / 8));             // 256 B
        pipe.InitBuffer(workBuf, 512 * sizeof(float));     // 2 KB
        pipe.InitBuffer(redBuf, 32 * sizeof(float));       // 128 B
    }

    __aicore__ inline void LoadTileMask(
        LocalTensor<uint32_t>& bmLoc, uint64_t bm_row_off, int32_t off, int32_t n) {
        int32_t w_off = off >> 5;
        int32_t n_words = (n + 31) >> 5;
        Duplicate(bmLoc, (uint32_t)0u, BM_WORDS);
        PipeBarrier<PIPE_ALL>();
        DataCopyExtParams bmParams{1, static_cast<uint32_t>(n_words * sizeof(uint32_t)), 0, 0, 0};
        DataCopyPadExtParams<uint32_t> padU32{false, 0, 0, 0};
        DataCopyPad(bmLoc, bmGm[bm_row_off + w_off], bmParams, padU32);
        PipeBarrier<PIPE_ALL>();
        int32_t rem = n & 31;
        if (rem != 0) {
            uint32_t last_w = bmLoc.GetValue(n_words - 1);
            last_w &= ((1u << rem) - 1u);
            bmLoc.SetValue(n_words - 1, last_w);
            PipeBarrier<PIPE_ALL>();
        }
    }

    __aicore__ inline void Process() {
        int32_t coreIdx = GetBlockIdx();
        int32_t coreNum = GetBlockNum();

        LocalTensor<float> lLoc = lBuf.Get<float>();
        LocalTensor<float> tmpLoc = tmpBuf.Get<float>();
        LocalTensor<float> zeroLoc = zeroBuf.Get<float>();
        LocalTensor<float> negLoc = negBuf.Get<float>();
        LocalTensor<uint32_t> bmLoc = bmBuf.Get<uint32_t>();
        LocalTensor<uint8_t> bmMask = bmBuf.Get<uint8_t>();
        LocalTensor<uint8_t> cmpLo = cmpLoBuf.Get<uint8_t>();
        LocalTensor<uint8_t> cmpHi = cmpHiBuf.Get<uint8_t>();
        LocalTensor<uint32_t> cmpLoU32 = cmpLoBuf.Get<uint32_t>();
        LocalTensor<uint32_t> cmpHiU32 = cmpHiBuf.Get<uint32_t>();
        LocalTensor<float> workLoc = workBuf.Get<float>();
        LocalTensor<float> redLoc = redBuf.Get<float>();

        Duplicate(zeroLoc, 0.0f, TILE);
        Duplicate(negLoc, -1e30f, TILE);
        PipeBarrier<PIPE_ALL>();

        float hist_sum[256];
        float hist_comp[256];
        uint32_t hist_cnt[256];
        uint32_t hist_last[256];

        DataCopyPadExtParams<float> padF32{false, 0, 0, 0};

        for (int32_t b = coreIdx; b < B; b += coreNum) {
            uint64_t row_off = (uint64_t)b * V;
            uint64_t bm_row_off = (uint64_t)b * bm_stride;

            // Pass 1A: find row max over allowed tokens
            float gmax = -1e30f;
            bool any_allowed = false;

            for (int32_t off = 0; off < V; off += TILE) {
                int32_t n = (V - off < TILE) ? (V - off) : TILE;
                int32_t n_pad = ((n + 63) / 64) * 64;
                LoadTileMask(bmLoc, bm_row_off, off, n);

                int32_t n_words = (n + 31) >> 5;
                bool tile_any = false;
                for (int32_t w = 0; w < n_words; ++w) {
                    if (bmLoc.GetValue(w) != 0u) { tile_any = true; break; }
                }
                if (!tile_any) continue;
                any_allowed = true;

                DataCopyExtParams lParams{1, static_cast<uint32_t>(n * sizeof(float)), 0, 0, 0};
                DataCopyPad(lLoc, lGm[row_off + off], lParams, padF32);
                PipeBarrier<PIPE_ALL>();

                Muls(lLoc, lLoc, inv_temp, n_pad);
                PipeBarrier<PIPE_V>();
                Select(lLoc, bmMask, lLoc, negLoc, SELMODE::VSEL_TENSOR_TENSOR_MODE, n_pad);
                PipeBarrier<PIPE_V>();
                ReduceMax<float>(redLoc, lLoc, workLoc, n_pad, false);
                PipeBarrier<PIPE_ALL>();
                float tmax = redLoc.GetValue(0);
                if (tmax > gmax) gmax = tmax;
            }

            if (!any_allowed) {
                for (int32_t off = 0; off < V; off += TILE) {
                    int32_t n = (V - off < TILE) ? (V - off) : TILE;
                    DataCopyExtParams pParams{1, static_cast<uint32_t>(n * sizeof(float)), 0, 0, 0};
                    DataCopyPad(pGm[row_off + off], zeroLoc, pParams);
                }
                PipeBarrier<PIPE_ALL>();
                continue;
            }

            // Pass 1B: compute sum of exp(x - gmax)
            float gsum = 0.0f;
            float gsum_comp = 0.0f;
            for (int32_t off = 0; off < V; off += TILE) {
                int32_t n = (V - off < TILE) ? (V - off) : TILE;
                int32_t n_pad = ((n + 63) / 64) * 64;
                LoadTileMask(bmLoc, bm_row_off, off, n);

                int32_t n_words = (n + 31) >> 5;
                bool tile_any = false;
                for (int32_t w = 0; w < n_words; ++w) {
                    if (bmLoc.GetValue(w) != 0u) { tile_any = true; break; }
                }
                if (!tile_any) continue;

                DataCopyExtParams lParams{1, static_cast<uint32_t>(n * sizeof(float)), 0, 0, 0};
                DataCopyPad(lLoc, lGm[row_off + off], lParams, padF32);
                PipeBarrier<PIPE_ALL>();

                Muls(lLoc, lLoc, inv_temp, n_pad);
                PipeBarrier<PIPE_V>();
                Adds(lLoc, lLoc, -gmax, n_pad);
                PipeBarrier<PIPE_V>();
                Exp(lLoc, lLoc, n_pad);
                PipeBarrier<PIPE_V>();
                Select(lLoc, bmMask, lLoc, zeroLoc, SELMODE::VSEL_TENSOR_TENSOR_MODE, n_pad);
                PipeBarrier<PIPE_V>();
                ReduceSum<float>(redLoc, lLoc, workLoc, n_pad);
                PipeBarrier<PIPE_ALL>();
                kahan_add(gsum, gsum_comp, redLoc.GetValue(0));
            }
            float inv_z = 1.0f / gsum;

            // Pass 2: write softmax p to pGm AND build radix pass-0 histogram (bits 31..24)
            for (int32_t bk = 0; bk < 256; ++bk) {
                hist_sum[bk] = 0.0f;
                hist_comp[bk] = 0.0f;
                hist_cnt[bk] = 0u;
                hist_last[bk] = 0u;
            }
            for (int32_t off = 0; off < V; off += TILE) {
                int32_t n = (V - off < TILE) ? (V - off) : TILE;
                int32_t n_pad = ((n + 63) / 64) * 64;
                LoadTileMask(bmLoc, bm_row_off, off, n);

                int32_t n_words = (n + 31) >> 5;
                bool tile_any = false;
                for (int32_t w = 0; w < n_words; ++w) {
                    if (bmLoc.GetValue(w) != 0u) { tile_any = true; break; }
                }
                DataCopyExtParams pParams{1, static_cast<uint32_t>(n * sizeof(float)), 0, 0, 0};
                if (!tile_any) {
                    DataCopyPad(pGm[row_off + off], zeroLoc, pParams);
                    PipeBarrier<PIPE_ALL>();
                    continue;
                }

                DataCopyPad(lLoc, lGm[row_off + off], pParams, padF32);
                PipeBarrier<PIPE_ALL>();

                Muls(lLoc, lLoc, inv_temp, n_pad);
                PipeBarrier<PIPE_V>();
                Adds(lLoc, lLoc, -gmax, n_pad);
                PipeBarrier<PIPE_V>();
                Exp(lLoc, lLoc, n_pad);
                PipeBarrier<PIPE_V>();
                Muls(lLoc, lLoc, inv_z, n_pad);
                PipeBarrier<PIPE_V>();
                Select(lLoc, bmMask, lLoc, zeroLoc, SELMODE::VSEL_TENSOR_TENSOR_MODE, n_pad);
                PipeBarrier<PIPE_ALL>();

                DataCopyPad(pGm[row_off + off], lLoc, pParams);
                PipeBarrier<PIPE_ALL>();

                for (int32_t w = 0; w < n_words; ++w) {
                    uint32_t mask_w = bmLoc.GetValue(w);
                    while (mask_w) {
                        int32_t bit = __builtin_ctz(mask_w);
                        mask_w &= (mask_w - 1u);
                        int32_t idx = (w << 5) + bit;
                        float p = lLoc.GetValue(idx);
                        if (p > 0.0f) {
                            uint32_t bits = *reinterpret_cast<uint32_t*>(&p);
                            uint32_t bk = (bits >> 24) & 0xFFu;
                            kahan_add(hist_sum[bk], hist_comp[bk], p);
                            hist_cnt[bk]++;
                            hist_last[bk] = bits;
                        }
                    }
                }
            }

            // Evaluate Pass-0 radix bucket
            uint32_t prefix = 0u;
            float acc = 0.0f;
            float acc_comp = 0.0f;
            bool done = false;
            float tau = 0.0f;
            float inv_kept = 1.0f;

            {
                int32_t hit = 0;
                for (int32_t bk = 255; bk >= 0; --bk) {
                    if (hist_cnt[bk] == 0u) continue;
                    float cand_sum = acc + hist_sum[bk];
                    if (cand_sum >= top_p) {
                        hit = bk;
                        if (hist_cnt[bk] == 1u) {
                            uint32_t tb = hist_last[bk];
                            tau = *reinterpret_cast<float*>(&tb);
                            inv_kept = 1.0f / cand_sum;
                            done = true;
                        }
                        break;
                    }
                    kahan_add(acc, acc_comp, hist_sum[bk]);
                }
                prefix = static_cast<uint32_t>(hit) << 24;
            }

            // Radix Passes 1, 2, 3 (shifts 16, 8, 0) with vector interval filter
            for (int32_t pass = 1; pass < 4 && !done; ++pass) {
                int32_t shift = 24 - pass * 8;
                uint32_t lo_bits = prefix;
                uint32_t hi_bits = prefix | ((1u << (shift + 8)) - 1u);
                float lo_f = *reinterpret_cast<float*>(&lo_bits);
                float hi_f = *reinterpret_cast<float*>(&hi_bits);

                for (int32_t bk = 0; bk < 256; ++bk) {
                    hist_sum[bk] = 0.0f;
                    hist_comp[bk] = 0.0f;
                    hist_cnt[bk] = 0u;
                    hist_last[bk] = 0u;
                }

                for (int32_t off = 0; off < V; off += TILE) {
                    int32_t n = (V - off < TILE) ? (V - off) : TILE;
                    int32_t n_pad = ((n + 63) / 64) * 64;
                    if (n < n_pad) {
                        Duplicate(lLoc, 0.0f, n_pad);
                        PipeBarrier<PIPE_ALL>();
                    }
                    DataCopyExtParams pParams{1, static_cast<uint32_t>(n * sizeof(float)), 0, 0, 0};
                    DataCopyPad(lLoc, pGm[row_off + off], pParams, padF32);
                    PipeBarrier<PIPE_ALL>();

                    CompareScalar(cmpLo, lLoc, lo_f, CMPMODE::GE, n_pad);
                    CompareScalar(cmpHi, lLoc, hi_f, CMPMODE::LE, n_pad);
                    PipeBarrier<PIPE_ALL>();

                    int32_t n_words = (n + 31) >> 5;
                    for (int32_t w = 0; w < n_words; ++w) {
                        uint32_t m = cmpLoU32.GetValue(w) & cmpHiU32.GetValue(w);
                        while (m) {
                            int32_t bit = __builtin_ctz(m);
                            m &= (m - 1u);
                            int32_t idx = (w << 5) + bit;
                            if (idx >= n) break;
                            float p = lLoc.GetValue(idx);
                            if (p > 0.0f) {
                                uint32_t bits = *reinterpret_cast<uint32_t*>(&p);
                                uint32_t bk = (bits >> shift) & 0xFFu;
                                kahan_add(hist_sum[bk], hist_comp[bk], p);
                                hist_cnt[bk]++;
                                hist_last[bk] = bits;
                            }
                        }
                    }
                }

                int32_t hit = 0;
                for (int32_t bk = 255; bk >= 0; --bk) {
                    if (hist_cnt[bk] == 0u) continue;
                    float cand_sum = acc + hist_sum[bk];
                    if (cand_sum >= top_p) {
                        hit = bk;
                        if (hist_cnt[bk] == 1u || pass == 3) {
                            uint32_t tb = (hist_cnt[bk] == 1u) ? hist_last[bk] : (prefix | (static_cast<uint32_t>(bk) << shift));
                            tau = *reinterpret_cast<float*>(&tb);
                            inv_kept = 1.0f / cand_sum;
                            done = true;
                        }
                        break;
                    }
                    kahan_add(acc, acc_comp, hist_sum[bk]);
                }
                prefix |= (static_cast<uint32_t>(hit) << shift);
            }

            if (!done) {
                tau = 0.0f;
                inv_kept = 1.0f;
            }

            // Final Pass: threshold p >= tau (and p > 0) and multiply by inv_kept
            for (int32_t off = 0; off < V; off += TILE) {
                int32_t n = (V - off < TILE) ? (V - off) : TILE;
                int32_t n_pad = ((n + 63) / 64) * 64;
                if (n < n_pad) {
                    Duplicate(lLoc, 0.0f, n_pad);
                    PipeBarrier<PIPE_ALL>();
                }
                DataCopyExtParams pParams{1, static_cast<uint32_t>(n * sizeof(float)), 0, 0, 0};
                DataCopyPad(lLoc, pGm[row_off + off], pParams, padF32);
                PipeBarrier<PIPE_ALL>();

                CompareScalar(cmpLo, lLoc, tau, CMPMODE::GE, n_pad);
                PipeBarrier<PIPE_V>();
                Muls(tmpLoc, lLoc, inv_kept, n_pad);
                PipeBarrier<PIPE_V>();
                Select(lLoc, cmpLo, tmpLoc, zeroLoc, SELMODE::VSEL_TENSOR_TENSOR_MODE, n_pad);
                PipeBarrier<PIPE_ALL>();
                DataCopyPad(pGm[row_off + off], lLoc, pParams);
                PipeBarrier<PIPE_ALL>();
            }
        }
    }

private:
    TPipe pipe;
    TBuf<TPosition::VECCALC> lBuf, tmpBuf, zeroBuf, negBuf, bmBuf, cmpLoBuf, cmpHiBuf, workBuf, redBuf;
    GlobalTensor<float> lGm, pGm;
    GlobalTensor<uint32_t> bmGm;
    int32_t B, V, bm_stride;
    float top_p, inv_temp;
};

extern "C" __global__ __aicore__ void fsm_bitmask_top_p_kernel(
    GM_ADDR logits, GM_ADDR bitmask, GM_ADDR probs,
    int32_t B, int32_t V, int32_t bm_stride,
    float top_p, float inv_temp) {
    FsmBitmaskTopPKernel op;
    op.Init(logits, bitmask, probs, B, V, bm_stride, top_p, inv_temp);
    op.Process();
}

void launch_fsm_bitmask_top_p(
    uint32_t blockDim, void* stream,
    void* logits, void* bitmask, void* probs,
    int32_t B, int32_t V, int32_t bm_stride,
    float top_p, float inv_temp) {
    fsm_bitmask_top_p_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(logits), reinterpret_cast<uint8_t*>(bitmask),
        reinterpret_cast<uint8_t*>(probs),
        B, V, bm_stride, top_p, inv_temp);
}
KERNEL_EOF

cat << 'SOL_EOF' > solution.py
import torch
import torch_npu
import c2a_ext

def fsm_bitmask_top_p_probs(
    logits: torch.Tensor,
    bitmask: torch.Tensor,
    top_p: float,
    temperature: float,
) -> torch.Tensor:
    return c2a_ext.fsm_bitmask_top_p_probs(
        logits.contiguous(),
        bitmask.contiguous(),
        float(top_p),
        float(temperature),
    )
SOL_EOF

bash build.sh
