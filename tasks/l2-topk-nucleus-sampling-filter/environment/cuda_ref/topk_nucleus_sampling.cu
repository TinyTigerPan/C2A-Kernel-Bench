// Reference SM90 CUDA implementation inspired by FlashInfer sampling.cuh
// Fused Softmax + Top-K (K <= 64) + Nucleus (Top-P) Filter + Renormalization
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cfloat>

namespace {

constexpr int kBlockThreads = 1024;
constexpr int kWarps = kBlockThreads / 32;
constexpr int kMaxCand = 2048;

struct ValIdx {
    float val;
    int32_t idx;
};

__device__ __forceinline__ bool better_pair(float v1, int32_t i1, float v2, int32_t i2) {
    return (v1 > v2) || (v1 == v2 && i1 < i2);
}

__device__ __forceinline__ float warp_reduce_max(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, offset));
    }
    return v;
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffff, v, offset);
    }
    return v;
}

__device__ __forceinline__ uint32_t float_to_ord(float f) {
    uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? (~u) : (u | 0x80000000u);
}

__device__ __forceinline__ float ord_to_float(uint32_t o) {
    uint32_t u = (o & 0x80000000u) ? (o & 0x7fffffffu) : (~o);
    return __uint_as_float(u);
}

__global__ void topk_nucleus_sampling_kernel(
    const float* __restrict__ logits,
    int32_t* __restrict__ out_indices,
    float* __restrict__ out_probs,
    int32_t B,
    int32_t V,
    int32_t K,
    float top_p,
    float inv_temp) {
    const int32_t b = blockIdx.x;
    if (b >= B) return;

    const int32_t tid = threadIdx.x;
    const int32_t lane = tid & 31;
    const int32_t warp = tid >> 5;
    const float* row = logits + static_cast<int64_t>(b) * V;

    __shared__ float s_warp_max[kWarps];
    __shared__ float s_warp_sum[kWarps];
    __shared__ ValIdx s_cand[kMaxCand];
    __shared__ int32_t s_cand_cnt;
    __shared__ float s_row_max;
    __shared__ float s_row_sum;
    __shared__ int32_t s_fallback;
    __shared__ int32_t s_ge_cnt;

    float m_t = -FLT_MAX;
    float d_t = 0.0f;
    bool has_elem = false;

    const int32_t num_v4 = V / 4;
    const int32_t v4_end = num_v4 * 4;
    const bool aligned4 = ((reinterpret_cast<uintptr_t>(row) & 15) == 0);

    if (aligned4) {
        const float4* row4 = reinterpret_cast<const float4*>(row);
        for (int32_t i = tid; i < num_v4; i += kBlockThreads) {
            has_elem = true;
            float4 f4 = row4[i];
            float xs[4] = {f4.x * inv_temp, f4.y * inv_temp, f4.z * inv_temp, f4.w * inv_temp};
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                float x = xs[u];
                if (x > m_t) {
                    d_t = d_t * __expf(m_t - x) + 1.0f;
                    m_t = x;
                } else {
                    d_t += __expf(x - m_t);
                }
            }
        }
        for (int32_t v = v4_end + tid; v < V; v += kBlockThreads) {
            has_elem = true;
            float x = row[v] * inv_temp;
            if (x > m_t) {
                d_t = d_t * __expf(m_t - x) + 1.0f;
                m_t = x;
            } else {
                d_t += __expf(x - m_t);
            }
        }
    } else {
        for (int32_t v = tid; v < V; v += kBlockThreads) {
            has_elem = true;
            float x = row[v] * inv_temp;
            if (x > m_t) {
                d_t = d_t * __expf(m_t - x) + 1.0f;
                m_t = x;
            } else {
                d_t += __expf(x - m_t);
            }
        }
    }

    float w_max = warp_reduce_max(m_t);
    if (lane == 0) s_warp_max[warp] = w_max;
    __syncthreads();

    if (warp == 0) {
        float bm = s_warp_max[lane];
        bm = warp_reduce_max(bm);
        if (lane == 0) s_row_max = bm;
    }
    __syncthreads();

    const float row_max = s_row_max;
    float rescaled_d = has_elem ? (d_t * __expf(m_t - row_max)) : 0.0f;
    float w_sum = warp_reduce_sum(rescaled_d);
    if (lane == 0) s_warp_sum[warp] = w_sum;
    __syncthreads();

    if (warp == 0) {
        float bs = s_warp_sum[lane];
        bs = warp_reduce_sum(bs);
        if (lane == 0) s_row_sum = bs;
    }

    if (tid == 0) {
        s_cand_cnt = 0;
        s_fallback = 0;
    }
    __syncthreads();

    const uint32_t my_ord = has_elem ? float_to_ord(m_t) : 0u;
    int32_t active_threads = (V < kBlockThreads) ? V : kBlockThreads;
    int32_t target_k = (K < active_threads) ? K : active_threads;

    uint64_t lo = 0ULL;
    uint64_t hi = 0xffffffffULL;
    if (!aligned4 || num_v4 >= K) {
        for (int iter = 0; iter < 32; ++iter) {
            uint64_t mid = (lo + hi + 1ULL) >> 1;
            int ge = (has_elem && static_cast<uint64_t>(my_ord) >= mid) ? 1 : 0;
            int w_cnt = __popc(__ballot_sync(0xffffffff, ge));
            if (lane == 0) s_warp_max[warp] = __int_as_float(w_cnt);
            __syncthreads();
            if (warp == 0) {
                int tot = __float_as_int(s_warp_max[lane]);
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    tot += __shfl_xor_sync(0xffffffff, tot, off);
                }
                if (lane == 0) s_ge_cnt = tot;
            }
            __syncthreads();
            if (s_ge_cnt >= target_k) {
                lo = mid;
            } else {
                hi = mid - 1ULL;
            }
        }
    }
    const float tau = (aligned4 && num_v4 < K) ? -FLT_MAX : ord_to_float(static_cast<uint32_t>(lo));

    if (has_elem && m_t >= tau) {
        if (aligned4) {
            const float4* row4 = reinterpret_cast<const float4*>(row);
            for (int32_t i = tid; i < num_v4; i += kBlockThreads) {
                float4 f4 = row4[i];
                float xs[4] = {f4.x * inv_temp, f4.y * inv_temp, f4.z * inv_temp, f4.w * inv_temp};
                int32_t base = i * 4;
                #pragma unroll
                for (int u = 0; u < 4; ++u) {
                    if (xs[u] >= tau) {
                        int32_t pos = atomicAdd(&s_cand_cnt, 1);
                        if (pos < kMaxCand) {
                            s_cand[pos].val = xs[u];
                            s_cand[pos].idx = base + u;
                        } else {
                            s_fallback = 1;
                        }
                    }
                }
            }
            for (int32_t v = v4_end + tid; v < V; v += kBlockThreads) {
                float x = row[v] * inv_temp;
                if (x >= tau) {
                    int32_t pos = atomicAdd(&s_cand_cnt, 1);
                    if (pos < kMaxCand) {
                        s_cand[pos].val = x;
                        s_cand[pos].idx = v;
                    } else {
                        s_fallback = 1;
                    }
                }
            }
        } else {
            for (int32_t v = tid; v < V; v += kBlockThreads) {
                float x = row[v] * inv_temp;
                if (x >= tau) {
                    int32_t pos = atomicAdd(&s_cand_cnt, 1);
                    if (pos < kMaxCand) {
                        s_cand[pos].val = x;
                        s_cand[pos].idx = v;
                    } else {
                        s_fallback = 1;
                    }
                }
            }
        }
    }
    __syncthreads();

    __shared__ ValIdx topk[64];
    __shared__ float probs[64];
    if (tid == 0) {
        if (!s_fallback) {
            int32_t cnt = s_cand_cnt;
            for (int i = 0; i < K; ++i) {
                topk[i].val = -FLT_MAX;
                topk[i].idx = INT32_MAX;
            }
            for (int32_t c = 0; c < cnt; ++c) {
                float cv = s_cand[c].val;
                int32_t ci = s_cand[c].idx;
                if (better_pair(cv, ci, topk[K - 1].val, topk[K - 1].idx)) {
                    int pos = K - 1;
                    while (pos > 0 && better_pair(cv, ci, topk[pos - 1].val, topk[pos - 1].idx)) {
                        topk[pos] = topk[pos - 1];
                        --pos;
                    }
                    topk[pos].val = cv;
                    topk[pos].idx = ci;
                }
            }
        } else {
            for (int i = 0; i < K; ++i) {
                topk[i].val = -FLT_MAX;
                topk[i].idx = INT32_MAX;
            }
            for (int32_t v = 0; v < V; ++v) {
                float cv = row[v] * inv_temp;
                if (better_pair(cv, v, topk[K - 1].val, topk[K - 1].idx)) {
                    int pos = K - 1;
                    while (pos > 0 && better_pair(cv, v, topk[pos - 1].val, topk[pos - 1].idx)) {
                        topk[pos] = topk[pos - 1];
                        --pos;
                    }
                    topk[pos].val = cv;
                    topk[pos].idx = v;
                }
            }
        }

        const float inv_sum = 1.0f / s_row_sum;
        float cum = 0.0f;
        float kept_sum = 0.0f;
        for (int i = 0; i < K; ++i) {
            float p = expf(topk[i].val - row_max) * inv_sum;
            if (i == 0 || cum < top_p) {
                probs[i] = p;
                kept_sum += p;
            } else {
                probs[i] = 0.0f;
            }
            cum += p;
        }
        const float inv_kept = (kept_sum > 0.0f) ? (1.0f / kept_sum) : 1.0f;
        int32_t* o_idx = out_indices + static_cast<int64_t>(b) * K;
        float* o_prob = out_probs + static_cast<int64_t>(b) * K;
        for (int i = 0; i < K; ++i) {
            o_idx[i] = topk[i].idx;
            o_prob[i] = probs[i] * inv_kept;
        }
    }
}

}  // namespace

extern "C" void launch_topk_nucleus_sampling_cuda(
    const float* logits,
    int32_t* out_indices,
    float* out_probs,
    int32_t B,
    int32_t V,
    int32_t K,
    float top_p,
    float temperature,
    cudaStream_t stream) {
    if (B <= 0 || V <= 0 || K <= 0) return;
    topk_nucleus_sampling_kernel<<<B, kBlockThreads, 0, stream>>>(
        logits, out_indices, out_probs, B, V, K, top_p, 1.0f / temperature);
}
