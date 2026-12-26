#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>

__global__ void bitnet_trit_gemm_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ w_packed,
    const float* __restrict__ w_scale,
    __nv_bfloat16* __restrict__ out,
    int M, int N, int K) {
    __shared__ int8_t trit_lut[243][5];
    int tid = threadIdx.x;
    for (int b = tid; b < 243; b += blockDim.x) {
        int v = b;
        trit_lut[b][0] = (int8_t)((v % 3) - 1); v /= 3;
        trit_lut[b][1] = (int8_t)((v % 3) - 1); v /= 3;
        trit_lut[b][2] = (int8_t)((v % 3) - 1); v /= 3;
        trit_lut[b][3] = (int8_t)((v % 3) - 1); v /= 3;
        trit_lut[b][4] = (int8_t)((v % 3) - 1);
    }
    __syncthreads();

    int warp_id = tid >> 5;
    int lane = tid & 31;
    int n = blockIdx.x * 4 + warp_id;
    int m0 = blockIdx.y * 8;
    if (n >= N || m0 >= M) return;
    int m_cnt = M - m0;
    if (m_cnt > 8) m_cnt = 8;

    int K5 = K / 5;
    const uint8_t* w_row = w_packed + (int64_t)n * K5;

    float acc[8] = {0,0,0,0,0,0,0,0};
    for (int g = lane; g < K5; g += 32) {
        uint8_t b = w_row[g];
        int8_t t0 = trit_lut[b][0];
        int8_t t1 = trit_lut[b][1];
        int8_t t2 = trit_lut[b][2];
        int8_t t3 = trit_lut[b][3];
        int8_t t4 = trit_lut[b][4];
        int base_k = g * 5;
        #pragma unroll
        for (int dm = 0; dm < 8; ++dm) {
            if (dm < m_cnt) {
                const __nv_bfloat16* xr = x + (int64_t)(m0 + dm) * K + base_k;
                acc[dm] += t0 * __bfloat162float(xr[0])
                         + t1 * __bfloat162float(xr[1])
                         + t2 * __bfloat162float(xr[2])
                         + t3 * __bfloat162float(xr[3])
                         + t4 * __bfloat162float(xr[4]);
            }
        }
    }
    float sc = w_scale[n];
    #pragma unroll
    for (int dm = 0; dm < 8; ++dm) {
        if (dm < m_cnt) {
            float a = acc[dm];
            for (int mask = 16; mask > 0; mask >>= 1)
                a += __shfl_xor_sync(0xffffffff, a, mask);
            if (lane == 0) {
                out[(int64_t)(m0 + dm) * N + n] = __float2bfloat16(a * sc);
            }
        }
    }
}

extern "C" void bitnet_trit_gemm_cuda(
    const void* x, const void* w_packed, const void* w_scale, void* out,
    int M, int N, int K) {
    dim3 grid((N + 3) / 4, (M + 7) / 8);
    bitnet_trit_gemm_kernel<<<grid, 128>>>(
        (const __nv_bfloat16*)x, (const uint8_t*)w_packed,
        (const float*)w_scale, (__nv_bfloat16*)out, M, N, K);
}
