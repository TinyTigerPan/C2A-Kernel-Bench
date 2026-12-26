#include <cuda_runtime.h>
#include <stdint.h>
#include <math.h>

constexpr float INV_2PI = 0.15915494309189533577f;

__device__ __forceinline__ float es_phi(float s, float beta, float inv_half_w) {
    float t = s * inv_half_w;
    float arg = 1.0f - t * t;
    arg = (arg > 0.0f) ? arg : 0.0f;
    return expf(beta * (sqrtf(arg) - 1.0f));
}

__device__ __forceinline__ int wrap_mod(int i, int N) {
    int r = i % N;
    return (r < 0) ? (r + N) : r;
}

__global__ void cufinufft_es_spread_3d_kernel(
    const float* __restrict__ x,
    const float* __restrict__ y,
    const float* __restrict__ z,
    const float* __restrict__ c_re,
    const float* __restrict__ c_im,
    float* __restrict__ grid_re,
    float* __restrict__ grid_im,
    int M, int N, float beta, int w
) {
    int m = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= M) return;

    float scale = (float)N * INV_2PI;
    float gx = x[m] * scale;
    float gy = y[m] * scale;
    float gz = z[m] * scale;

    int half = w >> 1;
    float inv_half = 2.0f / (float)w;

    int i0x = (int)floorf(gx) - (half - 1);
    int i0y = (int)floorf(gy) - (half - 1);
    int i0z = (int)floorf(gz) - (half - 1);

    float px[8], py[8], pz[8];
    int ix_arr[8], iy_arr[8], iz_arr[8];

    for (int k = 0; k < w; ++k) {
        px[k] = es_phi((float)(i0x + k) - gx, beta, inv_half);
        py[k] = es_phi((float)(i0y + k) - gy, beta, inv_half);
        pz[k] = es_phi((float)(i0z + k) - gz, beta, inv_half);
        ix_arr[k] = wrap_mod(i0x + k, N);
        iy_arr[k] = wrap_mod(i0y + k, N);
        iz_arr[k] = wrap_mod(i0z + k, N);
    }

    float cre = c_re[m];
    float cim = c_im[m];

    for (int kz = 0; kz < w; ++kz) {
        int iz = iz_arr[kz];
        float wz_re = cre * pz[kz];
        float wz_im = cim * pz[kz];
        size_t z_off = (size_t)iz * N * N;
        for (int ky = 0; ky < w; ++ky) {
            int iy = iy_arr[ky];
            float wyz_re = wz_re * py[ky];
            float wyz_im = wz_im * py[ky];
            size_t yz_off = z_off + (size_t)iy * N;
            for (int kx = 0; kx < w; ++kx) {
                size_t idx = yz_off + ix_arr[kx];
                float wx = px[kx];
                atomicAdd(&grid_re[idx], wyz_re * wx);
                atomicAdd(&grid_im[idx], wyz_im * wx);
            }
        }
    }
}

extern "C" void launch_cufinufft_es_spread_3d(
    const float* x, const float* y, const float* z,
    const float* c_re, const float* c_im,
    float* grid_re, float* grid_im,
    int M, int N, float beta, int w, void* stream
) {
    int threads = 256;
    int blocks = (M + threads - 1) / threads;
    cufinufft_es_spread_3d_kernel<<<blocks, threads, 0, (cudaStream_t)stream>>>(
        x, y, z, c_re, c_im, grid_re, grid_im, M, N, beta, w);
}
