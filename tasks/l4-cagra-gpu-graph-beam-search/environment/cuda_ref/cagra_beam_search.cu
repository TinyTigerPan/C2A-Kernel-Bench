#include <cuda_runtime.h>
#include <stdint.h>
#include <math.h>
#include <float.h>

constexpr int HASH_CAP = 1024;
constexpr int HASH_MASK = HASH_CAP - 1;
constexpr int MAX_BEAM = 64;
constexpr int MAX_DEG = 32;

__device__ __forceinline__ bool hash_try_insert(int* table, int key) {
    uint32_t slot = (static_cast<uint32_t>(key) * 2654435761u) & HASH_MASK;
    for (int p = 0; p < HASH_CAP; ++p) {
        int cur = table[slot];
        if (cur == key) return false;
        if (cur == -1) {
            table[slot] = key;
            return true;
        }
        slot = (slot + 1) & HASH_MASK;
    }
    return false;
}

__device__ __forceinline__ void insert_frontier(
    int* f_id, float* f_dist, uint8_t* f_exp, int& f_len, int beam_w, int nid, float dist
) {
    if (f_len == beam_w) {
        float last_d = f_dist[beam_w - 1];
        int last_id = f_id[beam_w - 1];
        if (dist > last_d || (dist == last_d && nid >= last_id)) return;
    }
    int pos = (f_len < beam_w) ? f_len : (beam_w - 1);
    if (f_len < beam_w) f_len++;
    while (pos > 0) {
        float pd = f_dist[pos - 1];
        int pid = f_id[pos - 1];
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

__global__ void cagra_beam_search_kernel(
    const float* __restrict__ queries,
    const float* __restrict__ dataset,
    const int* __restrict__ graph,
    const int* __restrict__ seeds,
    int* __restrict__ out_ids,
    float* __restrict__ out_dists,
    int Q, int N, int D, int deg, int topk, int beam_w, int max_iters
) {
    int q = blockIdx.x;
    if (q >= Q) return;
    int tid = threadIdx.x;

    __shared__ float q_vec[128];
    __shared__ int htable[HASH_CAP];
    __shared__ int f_id[MAX_BEAM];
    __shared__ float f_dist[MAX_BEAM];
    __shared__ uint8_t f_exp[MAX_BEAM];
    __shared__ int f_len;
    __shared__ int cand_ids[MAX_BEAM];
    __shared__ float cand_dists[MAX_BEAM];
    __shared__ int n_cands;
    __shared__ int expand_u;

    for (int d = tid; d < D; d += blockDim.x) {
        q_vec[d] = queries[q * D + d];
    }
    for (int i = tid; i < HASH_CAP; i += blockDim.x) {
        htable[i] = -1;
    }
    if (tid == 0) {
        f_len = 0;
        n_cands = 0;
    }
    __syncthreads();

    // Initialize candidates from seeds
    if (tid == 0) {
        int cnt = 0;
        for (int s = 0; s < beam_w; ++s) {
            int v = seeds[q * beam_w + s];
            if (v >= 0 && v < N && hash_try_insert(htable, v)) {
                cand_ids[cnt++] = v;
            }
        }
        n_cands = cnt;
    }
    __syncthreads();

    // Parallel distance computation: 1 warp per candidate (4 warps in block=128)
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int num_warps = blockDim.x >> 5;

    for (int c = warp_id; c < n_cands; c += num_warps) {
        int v = cand_ids[c];
        const float* row = dataset + (size_t)v * D;
        float acc = 0.0f;
        for (int d = lane; d < D; d += 32) {
            float diff = q_vec[d] - row[d];
            acc += diff * diff;
        }
        for (int off = 16; off > 0; off >>= 1) {
            acc += __shfl_down_sync(0xffffffff, acc, off);
        }
        if (lane == 0) cand_dists[c] = acc;
    }
    __syncthreads();

    if (tid == 0) {
        for (int c = 0; c < n_cands; ++c) {
            insert_frontier(f_id, f_dist, f_exp, f_len, beam_w, cand_ids[c], cand_dists[c]);
        }
    }
    __syncthreads();

    // Iterative beam expansion
    for (int it = 0; it < max_iters; ++it) {
        if (tid == 0) {
            int chosen = -1;
            for (int i = 0; i < f_len; ++i) {
                if (f_exp[i] == 0) {
                    f_exp[i] = 1;
                    chosen = f_id[i];
                    break;
                }
            }
            expand_u = chosen;
            int cnt = 0;
            if (chosen >= 0) {
                const int* nbrs = graph + (size_t)chosen * deg;
                for (int e = 0; e < deg; ++e) {
                    int v = nbrs[e];
                    if (v >= 0 && v < N && hash_try_insert(htable, v)) {
                        cand_ids[cnt++] = v;
                    }
                }
            }
            n_cands = cnt;
        }
        __syncthreads();
        if (expand_u < 0) break;

        for (int c = warp_id; c < n_cands; c += num_warps) {
            int v = cand_ids[c];
            const float* row = dataset + (size_t)v * D;
            float acc = 0.0f;
            for (int d = lane; d < D; d += 32) {
                float diff = q_vec[d] - row[d];
                acc += diff * diff;
            }
            for (int off = 16; off > 0; off >>= 1) {
                acc += __shfl_down_sync(0xffffffff, acc, off);
            }
            if (lane == 0) cand_dists[c] = acc;
        }
        __syncthreads();

        if (tid == 0) {
            for (int c = 0; c < n_cands; ++c) {
                insert_frontier(f_id, f_dist, f_exp, f_len, beam_w, cand_ids[c], cand_dists[c]);
            }
        }
        __syncthreads();
    }

    for (int k = tid; k < topk; k += blockDim.x) {
        if (k < f_len) {
            out_ids[q * topk + k] = f_id[k];
            out_dists[q * topk + k] = f_dist[k];
        } else {
            out_ids[q * topk + k] = -1;
            out_dists[q * topk + k] = INFINITY;
        }
    }
}

extern "C" void launch_cagra_beam_search(
    const float* queries, const float* dataset, const int* graph, const int* seeds,
    int* out_ids, float* out_dists,
    int Q, int N, int D, int deg, int topk, int beam_w, int max_iters, void* stream
) {
    cagra_beam_search_kernel<<<Q, 128, 0, (cudaStream_t)stream>>>(
        queries, dataset, graph, seeds, out_ids, out_dists,
        Q, N, D, deg, topk, beam_w, max_iters);
}
