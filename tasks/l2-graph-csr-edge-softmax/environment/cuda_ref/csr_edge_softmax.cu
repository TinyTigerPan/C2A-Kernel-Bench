/*
 * Multi-Head CSR Edge Softmax (DGL GAT / GraphTransformer style)
 * Reference SM90 CUDA Implementation for c2a_bench L2: l2-graph-csr-edge-softmax
 *
 * Signature:
 *   csr_edge_softmax(row_ptr: [N+1] int32, logits: [E, H] fp32) -> probs: [E, H] fp32
 *   1 <= H <= 64, E >= 0, N >= 0.
 *
 * Semantics:
 *   For each node u in [0, N-1], let [s, e) = [row_ptr[u], row_ptr[u+1]).
 *   If e > s, for each head h in [0, H-1]:
 *     m = max_{i in [s, e)} logits[i, h]
 *     denom = sum_{i in [s, e)} exp(logits[i, h] - m)
 *     probs[i, h] = exp(logits[i, h] - m) / denom
 *
 * Design:
 *   One CTA per node u, splitting threads across (edge_lane, head) so memory accesses
 *   logits[(s + edge_lane) * H + h] are fully coalesced across consecutive threads.
 *   Handles arbitrary node degree (deg = 0, small deg, and large hubs deg >= 2048)
 *   with numerically stable online 2-pass softmax and shared-memory reduction.
 */

#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

__device__ __forceinline__ void online_combine(
    float& m_a, float& s_a, float m_b, float s_b) {
    if (s_b == 0.0f) return;
    if (s_a == 0.0f) {
        m_a = m_b;
        s_a = s_b;
        return;
    }
    if (m_b > m_a) {
        s_a = s_a * expf(m_a - m_b) + s_b;
        m_a = m_b;
    } else {
        s_a = s_a + s_b * expf(m_b - m_a);
    }
}

template <int BLOCK_THREADS>
__global__ void csr_edge_softmax_cta_kernel(
    const int32_t* __restrict__ row_ptr,
    const float* __restrict__ logits,
    float* __restrict__ probs,
    int32_t N,
    int32_t H) {
    const int32_t u = static_cast<int32_t>(blockIdx.x);
    if (u >= N) return;

    const int32_t start = row_ptr[u];
    const int32_t end = row_ptr[u + 1];
    const int32_t deg = end - start;
    if (deg <= 0) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int e_stride = BLOCK_THREADS / H;
    const int active_threads = e_stride * H;

    __shared__ float smem_m[BLOCK_THREADS];
    __shared__ float smem_s[BLOCK_THREADS];

    const int e_lane = tid / H;
    const int h = tid - e_lane * H;

    float m = -INFINITY;
    float s = 0.0f;

    if (tid < active_threads) {
        for (int32_t e = start + e_lane; e < end; e += e_stride) {
            const float x = logits[static_cast<int64_t>(e) * H + h];
            if (s == 0.0f) {
                m = x;
                s = 1.0f;
            } else if (x > m) {
                s = s * expf(m - x) + 1.0f;
                m = x;
            } else {
                s += expf(x - m);
            }
        }
    }

    smem_m[tid] = m;
    smem_s[tid] = s;
    __syncthreads();

    // Reduce across e_stride lanes per head h
    const int used_groups = (deg < e_stride) ? deg : e_stride;
    if (tid < H) {
        float fm = smem_m[tid];
        float fs = smem_s[tid];
        for (int g = 1; g < used_groups; ++g) {
            const int idx = g * H + tid;
            online_combine(fm, fs, smem_m[idx], smem_s[idx]);
        }
        smem_m[tid] = fm;
        smem_s[tid] = (fs > 0.0f) ? (1.0f / fs) : 0.0f;
    }
    __syncthreads();

    if (tid < active_threads) {
        const float fm = smem_m[h];
        const float inv_s = smem_s[h];
        for (int32_t e = start + e_lane; e < end; e += e_stride) {
            const int64_t off = static_cast<int64_t>(e) * H + h;
            probs[off] = expf(logits[off] - fm) * inv_s;
        }
    }
}

}  // namespace

extern "C" void launch_csr_edge_softmax_cuda(
    const int32_t* row_ptr,
    const float* logits,
    float* probs,
    int32_t N,
    int32_t E,
    int32_t H,
    cudaStream_t stream) {
    if (N <= 0 || E <= 0 || H <= 0) return;
    if (H <= 16) {
        csr_edge_softmax_cta_kernel<128><<<N, 128, 0, stream>>>(
            row_ptr, logits, probs, N, H);
    } else {
        csr_edge_softmax_cta_kernel<256><<<N, 256, 0, stream>>>(
            row_ptr, logits, probs, N, H);
    }
}
