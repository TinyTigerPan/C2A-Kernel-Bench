#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

// Native CUDA sm_90 Synthetic Aperture Radar (SAR) 2D Time-Domain Backprojection
// Inspired by atalNZM/Synthetic-Aperture-Radar-Backprojection-Imager (kernels.cuh)

__global__ void sar_backprojection_kernel(
    const float* __restrict__ pulses_re,  // [N_pulses, N_range]
    const float* __restrict__ pulses_im,  // [N_pulses, N_range]
    const float* __restrict__ plat_pos,   // [N_pulses, 3]
    const float* __restrict__ img_x,      // [H, W]
    const float* __restrict__ img_y,      // [H, W]
    float* __restrict__ img_re,           // [H, W]
    float* __restrict__ img_im,           // [H, W]
    int N_pixels,
    int N_pulses,
    int N_range,
    float r0,
    float inv_dr,
    float k_phase)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N_pixels) return;

    float x = img_x[idx];
    float y = img_y[idx];
    float acc_re = 0.0f;
    float acc_im = 0.0f;
    float max_u = (float)(N_range - 1);

    for (int p = 0; p < N_pulses; ++p) {
        float px = plat_pos[p * 3 + 0];
        float py = plat_pos[p * 3 + 1];
        float pz = plat_pos[p * 3 + 2];
        float dx = x - px;
        float dy = y - py;
        float R = sqrtf(dx * dx + dy * dy + pz * pz);
        float u = (R - r0) * inv_dr;
        if (u >= 0.0f && u < max_u) {
            int bin = (int)floorf(u);
            float frac = u - (float)bin;
            const float* pr = pulses_re + (size_t)p * N_range + bin;
            const float* pi = pulses_im + (size_t)p * N_range + bin;
            float s_re = pr[0] + frac * (pr[1] - pr[0]);
            float s_im = pi[0] + frac * (pi[1] - pi[0]);
            float phi = k_phase * R;
            float s, c;
            sincosf(phi, &s, &c);
            acc_re += s_re * c - s_im * s;
            acc_im += s_re * s + s_im * c;
        }
    }
    img_re[idx] = acc_re;
    img_im[idx] = acc_im;
}

extern "C" void launch_sar_backprojection(
    const float* pulses_re, const float* pulses_im,
    const float* plat_pos, const float* img_x, const float* img_y,
    float* img_re, float* img_im,
    int H, int W, int N_pulses, int N_range,
    float r0, float dr, float k_phase,
    cudaStream_t stream)
{
    int N_pixels = H * W;
    int threads = 256;
    int blocks = (N_pixels + threads - 1) / threads;
    sar_backprojection_kernel<<<blocks, threads, 0, stream>>>(
        pulses_re, pulses_im, plat_pos, img_x, img_y, img_re, img_im,
        N_pixels, N_pulses, N_range, r0, 1.0f / dr, k_phase);
}
