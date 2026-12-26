#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <math.h>
#include <stdint.h>

// Fused Evoformer / Pairformer Triangle Attention with Pair Bias, Additive Mask & Output Gate
// Online Flash-style softmax without materializing [B, H, N, N] attention probabilities to HBM
__global__ void evoformer_pair_attn_kernel(
    const __nv_bfloat16* __restrict__ q,         // [B, H, N, D]
    const __nv_bfloat16* __restrict__ k,         // [B, H, N, D]
    const __nv_bfloat16* __restrict__ v,         // [B, H, N, D]
    const __nv_bfloat16* __restrict__ pair_bias, // [B, H, N, N]
    const float* __restrict__ mask,              // [B, 1, 1, N]
    const __nv_bfloat16* __restrict__ gate,      // [B, H, N, D]
    __nv_bfloat16* __restrict__ out,             // [B, H, N, D]
    int64_t B, int64_t H, int64_t N, int64_t D, float scale
) {
    // One warp/block (32 or 64 threads = D) per (b, h, i)
    int64_t row = blockIdx.x;
    int64_t i = row % N;
    int64_t tmp = row / N;
    int64_t h = tmp % H;
    int64_t b = tmp / H;
    if (b >= B) return;

    int32_t d = threadIdx.x;
    __shared__ float s_q[64];
    __shared__ float s_dot[64];

    int64_t bh_base = (b * H + h) * N;
    int64_t qi_off = (bh_base + i) * D;
    if (d < D) s_q[d] = __bfloat162float(q[qi_off + d]) * scale;
    __syncthreads();

    float m_prev = -1e30f;
    float l_prev = 0.0f;
    float acc = 0.0f;

    int64_t bias_row = (bh_base + i) * N;
    int64_t mask_base = b * N;

    for (int64_t j = 0; j < N; ++j) {
        int64_t kj_off = (bh_base + j) * D;
        float prod = (d < D) ? (s_q[d] * __bfloat162float(k[kj_off + d])) : 0.0f;
        s_dot[d] = prod;
        __syncthreads();
        for (int stride = 32; stride > 0; stride >>= 1) {
            if (d < stride && (d + stride) < D) s_dot[d] += s_dot[d + stride];
            __syncthreads();
        }
        float score = s_dot[0] + __bfloat162float(pair_bias[bias_row + j]) + mask[mask_base + j];
        float m_new = fmaxf(m_prev, score);
        float rescale = expf(m_prev - m_new);
        float p = expf(score - m_new);
        l_prev = l_prev * rescale + p;
        if (d < D) {
            acc = acc * rescale + p * __bfloat162float(v[kj_off + d]);
        }
        m_prev = m_new;
        __syncthreads();
    }

    if (d < D) {
        float g = __bfloat162float(gate[qi_off + d]);
        float sig = 1.0f / (1.0f + expf(-g));
        out[qi_off + d] = __float2bfloat16((acc / l_prev) * sig);
    }
}
