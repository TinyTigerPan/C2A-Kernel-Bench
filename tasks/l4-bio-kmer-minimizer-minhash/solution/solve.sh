#!/usr/bin/env bash
set -euo pipefail
cd /workspace

cat << 'KERNEL_EOF' > csrc/kernel.cpp
#include "kernel_operator.h"
#include <cstdint>

using namespace AscendC;

constexpr int32_t WIN_TILE = 1024;
constexpr int32_t IN_UB_BYTES = 4096;
constexpr int32_t DQ_CAP = 2048;
constexpr int32_t DQ_MASK = DQ_CAP - 1;

__aicore__ inline uint64_t minimap2_hash64(uint64_t key, uint64_t mask) {
    key = (~key + (key << 21)) & mask;
    key = key ^ (key >> 24);
    key = ((key + (key << 3)) + (key << 8)) & mask;
    key = key ^ (key >> 14);
    key = ((key + (key << 2)) + (key << 4)) & mask;
    key = key ^ (key >> 28);
    key = (key + (key << 31)) & mask;
    return key;
}

class KmerMinimizerOracle {
public:
    __aicore__ inline void Init(
        GM_ADDR seqs_packed, GM_ADDR min_hashes, GM_ADDR min_pos,
        int32_t B_, int32_t L_bytes_, int32_t k_, int32_t w_) {
        B = B_;
        L_bytes = L_bytes_;
        L = L_bytes_ * 4;
        k = k_;
        w = w_;
        n_kmer = L - k + 1;
        n_win = n_kmer - w + 1;
        mask = (1ULL << (2 * k)) - 1ULL;
        shift_top = 2 * (k - 1);

        seqsGm.SetGlobalBuffer((__gm__ uint8_t*)seqs_packed, static_cast<uint32_t>(B) * L_bytes);
        outHGm.SetGlobalBuffer((__gm__ int64_t*)min_hashes, static_cast<uint32_t>(B) * n_win);
        outPGm.SetGlobalBuffer((__gm__ int32_t*)min_pos, static_cast<uint32_t>(B) * n_win);

        pipe.InitBuffer(inBuf, IN_UB_BYTES);
        pipe.InitBuffer(outHBuf, WIN_TILE * sizeof(int64_t));
        pipe.InitBuffer(outPBuf, WIN_TILE * sizeof(int32_t));
        pipe.InitBuffer(dqValBuf, DQ_CAP * sizeof(int64_t));
        pipe.InitBuffer(dqPosBuf, DQ_CAP * sizeof(int32_t));
    }

    __aicore__ inline void ProcessTile(
        int32_t b, int32_t w_start, int32_t w_cnt,
        LocalTensor<uint8_t>& inUb,
        LocalTensor<int64_t>& outHUb,
        LocalTensor<int32_t>& outPUb,
        LocalTensor<int64_t>& dqVal,
        LocalTensor<int32_t>& dqPos) {
        int32_t byte_start = w_start >> 2;
        int32_t base_end = w_start + w_cnt + w + k - 2;
        int32_t byte_end = (base_end + 3) >> 2;
        int32_t n_bytes = byte_end - byte_start;

        DataCopyExtParams inParams{1, static_cast<uint32_t>(n_bytes), 0, 0, 0};
        DataCopyPadExtParams<uint8_t> padParams{false, 0, 0, 0};
        DataCopyPad(inUb, seqsGm[static_cast<int64_t>(b) * L_bytes + byte_start], inParams, padParams);
        PipeBarrier<PIPE_ALL>();

        uint64_t fwd = 0ULL;
        uint64_t rev = 0ULL;
        for (int32_t t = 0; t < k - 1; ++t) {
            int32_t p = w_start + t;
            uint64_t base = (static_cast<uint64_t>(inUb.GetValue((p >> 2) - byte_start)) >> (2 * (p & 3))) & 3ULL;
            fwd = ((fwd << 2) | base) & mask;
            rev = (rev >> 2) | ((base ^ 3ULL) << shift_top);
        }

        int32_t dq_head = 0;
        int32_t dq_tail = 0;
        int32_t n_tile_kmers = w_cnt + w - 1;

        for (int32_t m = 0; m < n_tile_kmers; ++m) {
            int32_t p = w_start + k - 1 + m;
            uint64_t base = (static_cast<uint64_t>(inUb.GetValue((p >> 2) - byte_start)) >> (2 * (p & 3))) & 3ULL;
            fwd = ((fwd << 2) | base) & mask;
            rev = (rev >> 2) | ((base ^ 3ULL) << shift_top);
            uint64_t canon = (fwd < rev) ? fwd : rev;
            int64_t h = static_cast<int64_t>(minimap2_hash64(canon, mask));
            int32_t kpos = w_start + m;

            while (dq_tail != dq_head) {
                int32_t back = (dq_tail - 1) & DQ_MASK;
                if (dqVal.GetValue(back) > h) {
                    dq_tail = back;
                } else {
                    break;
                }
            }
            dqVal.SetValue(dq_tail, h);
            dqPos.SetValue(dq_tail, kpos);
            dq_tail = (dq_tail + 1) & DQ_MASK;

            int32_t expire = kpos - w;
            while (dq_head != dq_tail && dqPos.GetValue(dq_head) <= expire) {
                dq_head = (dq_head + 1) & DQ_MASK;
            }

            if (m >= w - 1) {
                int32_t wl = m - (w - 1);
                outHUb.SetValue(wl, dqVal.GetValue(dq_head));
                outPUb.SetValue(wl, dqPos.GetValue(dq_head));
            }
        }

        PipeBarrier<PIPE_ALL>();
        DataCopyExtParams outHParams{1, static_cast<uint32_t>(w_cnt * sizeof(int64_t)), 0, 0, 0};
        DataCopyExtParams outPParams{1, static_cast<uint32_t>(w_cnt * sizeof(int32_t)), 0, 0, 0};
        DataCopyPad(outHGm[static_cast<int64_t>(b) * n_win + w_start], outHUb, outHParams);
        DataCopyPad(outPGm[static_cast<int64_t>(b) * n_win + w_start], outPUb, outPParams);
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void Process() {
        int32_t coreIdx = GetBlockIdx();
        int32_t coreNum = GetBlockNum();
        LocalTensor<uint8_t> inUb = inBuf.Get<uint8_t>();
        LocalTensor<int64_t> outHUb = outHBuf.Get<int64_t>();
        LocalTensor<int32_t> outPUb = outPBuf.Get<int32_t>();
        LocalTensor<int64_t> dqVal = dqValBuf.Get<int64_t>();
        LocalTensor<int32_t> dqPos = dqPosBuf.Get<int32_t>();

        if ((n_win % 8) == 0) {
            int32_t tiles_per_read = (n_win + WIN_TILE - 1) / WIN_TILE;
            int64_t total_tiles = static_cast<int64_t>(B) * tiles_per_read;
            for (int64_t tid = coreIdx; tid < total_tiles; tid += coreNum) {
                int32_t b = static_cast<int32_t>(tid / tiles_per_read);
                int32_t t = static_cast<int32_t>(tid % tiles_per_read);
                int32_t w_start = t * WIN_TILE;
                int32_t w_cnt = n_win - w_start;
                if (w_cnt > WIN_TILE) w_cnt = WIN_TILE;
                ProcessTile(b, w_start, w_cnt, inUb, outHUb, outPUb, dqVal, dqPos);
            }
        } else {
            // Assign whole reads per core when n_win is not 32B-aligned
            for (int32_t b = coreIdx; b < B; b += coreNum) {
                for (int32_t w_start = 0; w_start < n_win; w_start += WIN_TILE) {
                    int32_t w_cnt = n_win - w_start;
                    if (w_cnt > WIN_TILE) w_cnt = WIN_TILE;
                    ProcessTile(b, w_start, w_cnt, inUb, outHUb, outPUb, dqVal, dqPos);
                }
            }
        }
    }

private:
    TPipe pipe;
    TBuf<TPosition::VECCALC> inBuf, outHBuf, outPBuf, dqValBuf, dqPosBuf;
    GlobalTensor<uint8_t> seqsGm;
    GlobalTensor<int64_t> outHGm;
    GlobalTensor<int32_t> outPGm;
    int32_t B, L_bytes, L, k, w, n_kmer, n_win, shift_top;
    uint64_t mask;
};

extern "C" __global__ __aicore__ void kmer_minimizer_kernel(
    GM_ADDR seqs_packed, GM_ADDR min_hashes, GM_ADDR min_pos,
    int32_t B, int32_t L_bytes, int32_t k, int32_t w) {
    KmerMinimizerOracle op;
    op.Init(seqs_packed, min_hashes, min_pos, B, L_bytes, k, w);
    op.Process();
}

void launch_kmer_minimizer(
    uint32_t blockDim, void* stream,
    void* seqs_packed, void* min_hashes, void* min_pos,
    int32_t B, int32_t L_bytes, int32_t k, int32_t w) {
    kmer_minimizer_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(seqs_packed),
        reinterpret_cast<uint8_t*>(min_hashes),
        reinterpret_cast<uint8_t*>(min_pos),
        B, L_bytes, k, w);
}
KERNEL_EOF

cat << 'SOL_EOF' > solution.py
import torch
import torch_npu
import c2a_ext

def kmer_minimizer_minhash(seqs_packed: torch.Tensor, k: int = 31, w: int = 19):
    return c2a_ext.kmer_minimizer_minhash(seqs_packed, k, w)
SOL_EOF

bash build.sh
python3 dev_bench.py
