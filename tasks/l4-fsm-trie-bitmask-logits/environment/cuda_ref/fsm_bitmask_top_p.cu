#include <cuda_runtime.h>
#include <stdint.h>
#include <math.h>
#include <float.h>

__device__ __forceinline__ float block_reduce_max(float val, float* smem) {
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    for (int off = 16; off > 0; off >>= 1)
        val = fmaxf(val, __shfl_down_sync(0xffffffff, val, off));
    if (lane == 0) smem[wid] = val;
    __syncthreads();
    val = (threadIdx.x < (blockDim.x >> 5)) ? smem[lane] : -INFINITY;
    if (wid == 0) {
        for (int off = 16; off > 0; off >>= 1)
            val = fmaxf(val, __shfl_down_sync(0xffffffff, val, off));
        if (lane == 0) smem[0] = val;
    }
    __syncthreads();
    return smem[0];
}

__device__ __forceinline__ float block_reduce_sum(float val, float* smem) {
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    for (int off = 16; off > 0; off >>= 1)
        val += __shfl_down_sync(0xffffffff, val, off);
    if (lane == 0) smem[wid] = val;
    __syncthreads();
    val = (threadIdx.x < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
    if (wid == 0) {
        for (int off = 16; off > 0; off >>= 1)
            val += __shfl_down_sync(0xffffffff, val, off);
        if (lane == 0) smem[0] = val;
    }
    __syncthreads();
    return smem[0];
}

__global__ void fsm_bitmask_top_p_kernel(
    const float* __restrict__ logits,
    const int32_t* __restrict__ bitmask,
    float* __restrict__ probs,
    int B, int V, int bm_stride, float top_p, float inv_temp
) {
    int b = blockIdx.x;
    if (b >= B) return;
    int tid = threadIdx.x;
    const float* row_l = logits + (size_t)b * V;
    const uint32_t* row_bm = reinterpret_cast<const uint32_t*>(bitmask + (size_t)b * bm_stride);
    float* row_p = probs + (size_t)b * V;

    __shared__ float smem[32];
    __shared__ double hist_sum[256];
    __shared__ uint32_t hist_cnt[256];
    __shared__ uint32_t hist_last_bits[256];
    __shared__ uint32_t s_prefix;
    __shared__ double s_acc;
    __shared__ int s_done;
    __shared__ float s_tau;
    __shared__ float s_inv_kept;

    // Pass 1: online max + sum of exp with bitmask
    float lmax = -INFINITY;
    float lsum = 0.0f;
    for (int v = tid; v < V; v += blockDim.x) {
        uint32_t word = row_bm[v >> 5];
        if ((word >> (v & 31)) & 1u) {
            float x = row_l[v] * inv_temp;
            if (x > lmax) {
                lsum = lsum * expf(lmax - x) + 1.0f;
                lmax = x;
            } else {
                lsum += expf(x - lmax);
            }
        }
    }
    float gmax = block_reduce_max(lmax, smem);
    if (!isfinite(gmax)) {
        for (int v = tid; v < V; v += blockDim.x) row_p[v] = 0.0f;
        return;
    }
    float adj = (isfinite(lmax)) ? lsum * expf(lmax - gmax) : 0.0f;
    float gsum = block_reduce_sum(adj, smem);
    float inv_z = 1.0f / gsum;

    // Initialize radix pass 0 histogram (bits 31..24)
    if (tid < 256) {
        hist_sum[tid] = 0.0;
        hist_cnt[tid] = 0;
        hist_last_bits[tid] = 0;
    }
    __syncthreads();

    // Pass 2: compute softmax probs -> row_p AND fill pass-0 radix histogram
    for (int v = tid; v < V; v += blockDim.x) {
        uint32_t word = row_bm[v >> 5];
        float p = 0.0f;
        if ((word >> (v & 31)) & 1u) {
            p = expf(row_l[v] * inv_temp - gmax) * inv_z;
        }
        row_p[v] = p;
        if (p > 0.0f) {
            uint32_t bits = __float_as_uint(p);
            uint32_t bucket = (bits >> 24) & 0xFFu;
            atomicAdd(&hist_sum[bucket], (double)p);
            atomicAdd(&hist_cnt[bucket], 1u);
            hist_last_bits[bucket] = bits;
        }
    }
    __syncthreads();

    if (tid == 0) {
        s_prefix = 0;
        s_acc = 0.0;
        s_done = 0;
        double acc = 0.0;
        int hit = 0;
        for (int bk = 255; bk >= 0; --bk) {
            if (hist_cnt[bk] == 0) continue;
            if (acc + hist_sum[bk] >= (double)top_p) {
                hit = bk;
                if (hist_cnt[bk] == 1) {
                    s_tau = __uint_as_float(hist_last_bits[bk]);
                    s_inv_kept = (float)(1.0 / (acc + hist_sum[bk]));
                    s_done = 1;
                }
                break;
            }
            acc += hist_sum[bk];
        }
        s_prefix = ((uint32_t)hit) << 24;
        s_acc = acc;
    }
    __syncthreads();

    // Remaining radix passes: shift = 16, 8, 0
    for (int pass = 1; pass < 4; ++pass) {
        if (s_done) break;
        int shift = 24 - pass * 8;
        uint32_t mask = ~((1u << (shift + 8)) - 1u);
        uint32_t pref = s_prefix;

        if (tid < 256) {
            hist_sum[tid] = 0.0;
            hist_cnt[tid] = 0;
            hist_last_bits[tid] = 0;
        }
        __syncthreads();

        for (int v = tid; v < V; v += blockDim.x) {
            float p = row_p[v];
            if (p > 0.0f) {
                uint32_t bits = __float_as_uint(p);
                if ((bits & mask) == pref) {
                    uint32_t bucket = (bits >> shift) & 0xFFu;
                    atomicAdd(&hist_sum[bucket], (double)p);
                    atomicAdd(&hist_cnt[bucket], 1u);
                    hist_last_bits[bucket] = bits;
                }
            }
        }
        __syncthreads();

        if (tid == 0) {
            double acc = s_acc;
            int hit = 0;
            for (int bk = 255; bk >= 0; --bk) {
                if (hist_cnt[bk] == 0) continue;
                if (acc + hist_sum[bk] >= (double)top_p) {
                    hit = bk;
                    if (hist_cnt[bk] == 1 || pass == 3) {
                        uint32_t tbits = (hist_cnt[bk] == 1) ? hist_last_bits[bk] : (pref | (((uint32_t)bk) << shift));
                        s_tau = __uint_as_float(tbits);
                        s_inv_kept = (float)(1.0 / (acc + hist_sum[bk]));
                        s_done = 1;
                    }
                    break;
                }
                acc += hist_sum[bk];
            }
            s_prefix = pref | (((uint32_t)hit) << shift);
            s_acc = acc;
        }
        __syncthreads();
    }

    float tau = s_tau;
    float inv_k = s_inv_kept;
    if (!s_done) {
        tau = 0.0f;
        inv_k = 1.0f;
    }

    // Final pass: threshold & renormalize
    for (int v = tid; v < V; v += blockDim.x) {
        float p = row_p[v];
        row_p[v] = (p >= tau && p > 0.0f) ? (p * inv_k) : 0.0f;
    }
}

extern "C" void launch_fsm_bitmask_top_p(
    const float* logits, const int32_t* bitmask, float* probs,
    int B, int V, int bm_stride, float top_p, float temperature, void* stream
) {
    fsm_bitmask_top_p_kernel<<<B, 256, 0, (cudaStream_t)stream>>>(
        logits, bitmask, probs, B, V, bm_stride, top_p, 1.0f / temperature);
}
