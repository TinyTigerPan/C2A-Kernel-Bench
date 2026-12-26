#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <math.h>
#include <stdint.h>

// Fused AlphaFold3 / OpenFold Outgoing Triangle Multiplicative Update
// a = a_proj * sigmoid(a_gate), b = b_proj * sigmoid(b_gate)
// t[b, i, j, c] = sum_k a[b, i, k, c] * b[b, j, k, c]
// out[b, i, j, c] = LayerNorm(t)[b, i, j, c] * sigmoid(out_gate[b, i, j, c])
__device__ __forceinline__ float fast_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__global__ void triangle_mul_outgoing_kernel(
    const __nv_bfloat16* __restrict__ a_proj,
    const __nv_bfloat16* __restrict__ a_gate,
    const __nv_bfloat16* __restrict__ b_proj,
    const __nv_bfloat16* __restrict__ b_gate,
    const __nv_bfloat16* __restrict__ out_gate,
    const float* __restrict__ ln_w,
    const float* __restrict__ ln_b,
    __nv_bfloat16* __restrict__ out,
    int64_t B, int64_t N, int64_t C, float eps
) {
    // One block per (b, i, j), threads handle c in [0, C)
    int64_t idx = blockIdx.x;
    int64_t j = idx % N;
    int64_t tmp = idx / N;
    int64_t i = tmp % N;
    int64_t b = tmp / N;
    if (b >= B) return;

    int32_t c = threadIdx.x;
    extern __shared__ float smem[]; // size C

    float acc = 0.0f;
    if (c < C) {
        int64_t a_base = ((b * N + i) * N) * C + c;
        int64_t b_base = ((b * N + j) * N) * C + c;
        for (int64_t k = 0; k < N; ++k) {
            int64_t oa = a_base + k * C;
            int64_t ob = b_base + k * C;
            float av = __bfloat162float(a_proj[oa]) * fast_sigmoid(__bfloat162float(a_gate[oa]));
            float bv = __bfloat162float(b_proj[ob]) * fast_sigmoid(__bfloat162float(b_gate[ob]));
            acc += av * bv;
        }
        smem[c] = acc;
    }
    __syncthreads();

    // LayerNorm across C
    __shared__ float s_mean, s_invstd;
    if (c == 0) {
        float sum = 0.0f;
        for (int64_t t = 0; t < C; ++t) sum += smem[t];
        float mean = sum / static_cast<float>(C);
        float var = 0.0f;
        for (int64_t t = 0; t < C; ++t) {
            float d = smem[t] - mean;
            var += d * d;
        }
        s_mean = mean;
        s_invstd = rsqrtf(var / static_cast<float>(C) + eps);
    }
    __syncthreads();

    if (c < C) {
        int64_t out_off = ((b * N + i) * N + j) * C + c;
        float t_norm = (acc - s_mean) * s_invstd * ln_w[c] + ln_b[c];
        float g = fast_sigmoid(__bfloat162float(out_gate[out_off]));
        out[out_off] = __float2bfloat16(t_norm * g);
    }
}
