#!/usr/bin/env bash
set -euo pipefail
cd /workspace

cat << 'KERNEL_EOF' > csrc/kernel.cpp
#include "kernel_operator.h"
#include <cstdint>

using namespace AscendC;

constexpr int32_t HASH_CAP = 1024;
constexpr uint32_t HASH_MASK = HASH_CAP - 1;
constexpr int32_t MAX_BEAM = 64;
constexpr int32_t MAX_D = 128;

class CagraBeamSearchKernel {
public:
    __aicore__ inline CagraBeamSearchKernel() {}
    __aicore__ inline void Init(
        GM_ADDR queries, GM_ADDR dataset, GM_ADDR graph, GM_ADDR seeds,
        GM_ADDR out_ids, GM_ADDR out_dists,
        int32_t Q, int32_t N, int32_t D, int32_t deg,
        int32_t topk, int32_t beam_w, int32_t max_iters) {
        qGm.SetGlobalBuffer((__gm__ float*)queries, (uint64_t)Q * D);
        dGm.SetGlobalBuffer((__gm__ float*)dataset, (uint64_t)N * D);
        gGm.SetGlobalBuffer((__gm__ int32_t*)graph, (uint64_t)N * deg);
        sGm.SetGlobalBuffer((__gm__ int32_t*)seeds, (uint64_t)Q * beam_w);
        oIdGm.SetGlobalBuffer((__gm__ int32_t*)out_ids, (uint64_t)Q * topk);
        oDstGm.SetGlobalBuffer((__gm__ float*)out_dists, (uint64_t)Q * topk);

        this->Q = Q;
        this->N = N;
        this->D = D;
        this->deg = deg;
        this->topk = topk;
        this->beam_w = beam_w;
        this->max_iters = max_iters;

        pipe.InitBuffer(qBuf, MAX_D * sizeof(float));                  // 512 B
        pipe.InitBuffer(vBuf, MAX_BEAM * MAX_D * sizeof(float));       // 32 KB
        pipe.InitBuffer(diffBuf, MAX_BEAM * MAX_D * sizeof(float));    // 32 KB
        pipe.InitBuffer(workBuf, 256 * sizeof(float));                 // 1 KB
        pipe.InitBuffer(redBuf, 32 * sizeof(float));                   // 128 B
        pipe.InitBuffer(seedBuf, MAX_BEAM * sizeof(int32_t));          // 256 B
        pipe.InitBuffer(nbrBuf, MAX_BEAM * sizeof(int32_t));           // 256 B
        pipe.InitBuffer(htBuf, HASH_CAP * sizeof(int32_t));            // 4 KB
        pipe.InitBuffer(outIdBuf, MAX_BEAM * sizeof(int32_t));         // 256 B
        pipe.InitBuffer(outDstBuf, MAX_BEAM * sizeof(float));          // 256 B
    }

    __aicore__ inline bool HashTryInsert(LocalTensor<int32_t>& ht, int32_t key) {
        uint32_t slot = (static_cast<uint32_t>(key) * 2654435761u) & HASH_MASK;
        for (int32_t p = 0; p < HASH_CAP; ++p) {
            int32_t cur = ht.GetValue(slot);
            if (cur == key) return false;
            if (cur == -1) {
                ht.SetValue(slot, key);
                return true;
            }
            slot = (slot + 1u) & HASH_MASK;
        }
        return false;
    }

    __aicore__ inline void InsertFrontier(
        int32_t* f_id, float* f_dist, uint8_t* f_exp, int32_t& f_len,
        int32_t nid, float dist) {
        if (f_len == beam_w) {
            float last_d = f_dist[beam_w - 1];
            int32_t last_id = f_id[beam_w - 1];
            if (dist > last_d || (dist == last_d && nid >= last_id)) return;
        }
        int32_t pos = (f_len < beam_w) ? f_len : (beam_w - 1);
        if (f_len < beam_w) f_len++;
        while (pos > 0) {
            float pd = f_dist[pos - 1];
            int32_t pid = f_id[pos - 1];
            if (dist < pd || (dist == pd && nid < pid)) {
                f_dist[pos] = pd;
                f_id[pos] = pid;
                f_exp[pos] = f_exp[pos - 1];
                pos--;
            } else {
                break;
            }
        }
        f_dist[pos] = dist;
        f_id[pos] = nid;
        f_exp[pos] = 0;
    }

    __aicore__ inline void EvalAndInsert(
        LocalTensor<float>& qLoc,
        LocalTensor<float>& vLoc,
        LocalTensor<float>& diffLoc,
        LocalTensor<float>& workLoc,
        LocalTensor<float>& redLoc,
        int32_t* cand_ids, int32_t n_cands,
        int32_t* f_id, float* f_dist, uint8_t* f_exp, int32_t& f_len) {
        if (n_cands <= 0) return;
        for (int32_t c = 0; c < n_cands; ++c) {
            DataCopy(vLoc[c * D], dGm[(uint64_t)cand_ids[c] * D], D);
        }
        PipeBarrier<PIPE_ALL>();
        for (int32_t c = 0; c < n_cands; ++c) {
            Sub(diffLoc[c * D], qLoc, vLoc[c * D], D);
        }
        PipeBarrier<PIPE_V>();
        Mul(diffLoc, diffLoc, diffLoc, n_cands * D);
        PipeBarrier<PIPE_V>();
        for (int32_t c = 0; c < n_cands; ++c) {
            ReduceSum<float>(redLoc, diffLoc[c * D], workLoc, D);
            PipeBarrier<PIPE_ALL>();
            float dist = redLoc.GetValue(0);
            InsertFrontier(f_id, f_dist, f_exp, f_len, cand_ids[c], dist);
        }
    }

    __aicore__ inline void Process() {
        int32_t coreIdx = GetBlockIdx();
        int32_t coreNum = GetBlockNum();

        LocalTensor<float> qLoc = qBuf.Get<float>();
        LocalTensor<float> vLoc = vBuf.Get<float>();
        LocalTensor<float> diffLoc = diffBuf.Get<float>();
        LocalTensor<float> workLoc = workBuf.Get<float>();
        LocalTensor<float> redLoc = redBuf.Get<float>();
        LocalTensor<int32_t> seedLoc = seedBuf.Get<int32_t>();
        LocalTensor<int32_t> nbrLoc = nbrBuf.Get<int32_t>();
        LocalTensor<int32_t> htLoc = htBuf.Get<int32_t>();
        LocalTensor<int32_t> outIdLoc = outIdBuf.Get<int32_t>();
        LocalTensor<float> outDstLoc = outDstBuf.Get<float>();

        int32_t f_id[MAX_BEAM];
        float f_dist[MAX_BEAM];
        uint8_t f_exp[MAX_BEAM];
        int32_t cand_ids[MAX_BEAM];

        DataCopyExtParams seedCopyParams{1, static_cast<uint32_t>(beam_w * sizeof(int32_t)), 0, 0, 0};
        DataCopyExtParams nbrCopyParams{1, static_cast<uint32_t>(deg * sizeof(int32_t)), 0, 0, 0};
        DataCopyExtParams outIdCopyParams{1, static_cast<uint32_t>(topk * sizeof(int32_t)), 0, 0, 0};
        DataCopyExtParams outDstCopyParams{1, static_cast<uint32_t>(topk * sizeof(float)), 0, 0, 0};
        DataCopyPadExtParams<int32_t> padI32{false, 0, 0, 0};

        uint32_t infBits = 0x7f800000u;
        float posInf = *reinterpret_cast<float*>(&infBits);

        for (int32_t q = coreIdx; q < Q; q += coreNum) {
            Duplicate(htLoc, (int32_t)-1, HASH_CAP);
            DataCopy(qLoc, qGm[(uint64_t)q * D], D);
            DataCopyPad(seedLoc, sGm[(uint64_t)q * beam_w], seedCopyParams, padI32);
            PipeBarrier<PIPE_ALL>();

            int32_t f_len = 0;
            int32_t n_cands = 0;
            for (int32_t s = 0; s < beam_w; ++s) {
                int32_t v = seedLoc.GetValue(s);
                if (v >= 0 && v < N && HashTryInsert(htLoc, v)) {
                    cand_ids[n_cands++] = v;
                }
            }
            EvalAndInsert(qLoc, vLoc, diffLoc, workLoc, redLoc, cand_ids, n_cands, f_id, f_dist, f_exp, f_len);

            for (int32_t it = 0; it < max_iters; ++it) {
                int32_t chosen = -1;
                for (int32_t i = 0; i < f_len; ++i) {
                    if (f_exp[i] == 0) {
                        f_exp[i] = 1;
                        chosen = f_id[i];
                        break;
                    }
                }
                if (chosen < 0) break;

                DataCopyPad(nbrLoc, gGm[(uint64_t)chosen * deg], nbrCopyParams, padI32);
                PipeBarrier<PIPE_ALL>();

                n_cands = 0;
                for (int32_t e = 0; e < deg; ++e) {
                    int32_t v = nbrLoc.GetValue(e);
                    if (v >= 0 && v < N && HashTryInsert(htLoc, v)) {
                        cand_ids[n_cands++] = v;
                    }
                }
                EvalAndInsert(qLoc, vLoc, diffLoc, workLoc, redLoc, cand_ids, n_cands, f_id, f_dist, f_exp, f_len);
            }

            for (int32_t k = 0; k < topk; ++k) {
                if (k < f_len) {
                    outIdLoc.SetValue(k, f_id[k]);
                    outDstLoc.SetValue(k, f_dist[k]);
                } else {
                    outIdLoc.SetValue(k, -1);
                    outDstLoc.SetValue(k, posInf);
                }
            }
            PipeBarrier<PIPE_ALL>();
            DataCopyPad(oIdGm[(uint64_t)q * topk], outIdLoc, outIdCopyParams);
            DataCopyPad(oDstGm[(uint64_t)q * topk], outDstLoc, outDstCopyParams);
            PipeBarrier<PIPE_ALL>();
        }
    }

private:
    TPipe pipe;
    TBuf<TPosition::VECCALC> qBuf, vBuf, diffBuf, workBuf, redBuf, seedBuf, nbrBuf, htBuf, outIdBuf, outDstBuf;
    GlobalTensor<float> qGm, dGm, oDstGm;
    GlobalTensor<int32_t> gGm, sGm, oIdGm;
    int32_t Q, N, D, deg, topk, beam_w, max_iters;
};

extern "C" __global__ __aicore__ void cagra_beam_search_kernel(
    GM_ADDR queries, GM_ADDR dataset, GM_ADDR graph, GM_ADDR seeds,
    GM_ADDR out_ids, GM_ADDR out_dists,
    int32_t Q, int32_t N, int32_t D, int32_t deg,
    int32_t topk, int32_t beam_w, int32_t max_iters) {
    CagraBeamSearchKernel op;
    op.Init(queries, dataset, graph, seeds, out_ids, out_dists, Q, N, D, deg, topk, beam_w, max_iters);
    op.Process();
}

void launch_cagra_beam_search(
    uint32_t blockDim, void* stream,
    void* queries, void* dataset, void* graph, void* seeds,
    void* out_ids, void* out_dists,
    int32_t Q, int32_t N, int32_t D, int32_t deg,
    int32_t topk, int32_t beam_w, int32_t max_iters) {
    cagra_beam_search_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(queries), reinterpret_cast<uint8_t*>(dataset),
        reinterpret_cast<uint8_t*>(graph), reinterpret_cast<uint8_t*>(seeds),
        reinterpret_cast<uint8_t*>(out_ids), reinterpret_cast<uint8_t*>(out_dists),
        Q, N, D, deg, topk, beam_w, max_iters);
}
KERNEL_EOF

cat << 'SOL_EOF' > solution.py
import torch
import torch_npu
import c2a_ext

def cagra_graph_beam_search(
    queries: torch.Tensor,
    dataset: torch.Tensor,
    graph: torch.Tensor,
    seeds: torch.Tensor,
    topk: int,
    beam_w: int,
    max_iters: int,
):
    return c2a_ext.cagra_graph_beam_search(
        queries.contiguous(),
        dataset.contiguous(),
        graph.contiguous(),
        seeds.contiguous(),
        int(topk),
        int(beam_w),
        int(max_iters),
    )
SOL_EOF

bash build.sh
