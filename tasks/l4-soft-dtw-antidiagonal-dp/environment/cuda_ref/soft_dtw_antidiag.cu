#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

__global__ void softdtw_sqdist_kernel(
    const float* __restrict__ x,
    const float* __restrict__ y,
    float* __restrict__ dmat,
    int B, int N, int M, int D) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    int b = blockIdx.z;
    if (i >= N || j >= M || b >= B) return;

    const float* xp = x + ((int64_t)b * N + i) * D;
    const float* yp = y + ((int64_t)b * M + j) * D;
    float s = 0.0f;
    for (int d = 0; d < D; ++d) {
        float df = xp[d] - yp[d];
        s += df * df;
    }
    dmat[((int64_t)b * N + i) * M + j] = s;
}

__global__ void softdtw_wavefront_kernel(
    const float* __restrict__ dmat,
    float* __restrict__ out,
    int B, int N, int M, float gamma) {
    int b = blockIdx.x;
    if (b >= B) return;
    int tid = threadIdx.x;
    int bdim = blockDim.x;

    extern __shared__ float smem[];
    int stride = N + 2;
    float* d_prev2 = smem;
    float* d_prev1 = smem + stride;
    float* d_curr  = smem + 2 * stride;

    const float INF = 1e30f;
    float inv_g = 1.0f / gamma;

    for (int i = tid; i < stride; i += bdim) {
        d_prev2[i] = INF;
        d_prev1[i] = INF;
        d_curr[i]  = INF;
    }
    __syncthreads();
    if (tid == 0) d_prev2[0] = 0.0f;
    __syncthreads();

    const float* db = dmat + (int64_t)b * N * M;
    for (int p = 2; p <= N + M; ++p) {
        int i_min = (p - M > 1) ? (p - M) : 1;
        int i_max = (p - 1 < N) ? (p - 1) : N;
        for (int i = i_min + tid; i <= i_max; i += bdim) {
            int j = p - i;
            float a = d_prev1[i - 1];
            float bv = d_prev1[i];
            float c = d_prev2[i - 1];
            float m = fminf(a, fminf(bv, c));
            float sm = m;
            if (m < 1e29f) {
                float e = 0.0f;
                if (a < 1e29f)  e += __expf((m - a) * inv_g);
                if (bv < 1e29f) e += __expf((m - bv) * inv_g);
                if (c < 1e29f)  e += __expf((m - c) * inv_g);
                sm = m - gamma * __logf(e);
            }
            d_curr[i] = db[(int64_t)(i - 1) * M + (j - 1)] + sm;
        }
        __syncthreads();
        float* tmp = d_prev2;
        d_prev2 = d_prev1;
        d_prev1 = d_curr;
        d_curr = tmp;
        for (int i = tid; i < stride; i += bdim) d_curr[i] = INF;
        __syncthreads();
    }

    if (tid == 0) out[b] = d_prev1[N];
}

extern "C" void softdtw_forward_cuda(
    const void* x, const void* y, void* dmat, void* out,
    int B, int N, int M, int D, float gamma) {
    dim3 block_d(16, 16);
    dim3 grid_d((M + 15) / 16, (N + 15) / 16, B);
    softdtw_sqdist_kernel<<<grid_d, block_d>>>(
        (const float*)x, (const float*)y, (float*)dmat, B, N, M, D);
    int threads = 256;
    if (N < threads) threads = ((N + 31) / 32) * 32;
    if (threads < 32) threads = 32;
    size_t smem_bytes = 3 * (size_t)(N + 2) * sizeof(float);
    softdtw_wavefront_kernel<<<B, threads, smem_bytes>>>(
        (const float*)dmat, (float*)out, B, N, M, gamma);
}
