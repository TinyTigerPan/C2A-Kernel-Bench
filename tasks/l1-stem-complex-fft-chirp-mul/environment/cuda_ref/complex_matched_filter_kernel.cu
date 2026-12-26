// Reference SM90 CUDA kernel for Fused Complex Matched Filter (Chirp Conjugate Mul + Window + Power)
// Inspired by cuSignal / cuFFT matched-filter callback
#include <cuda_runtime.h>
#include <cstdint>

__global__ void complex_matched_filter_vec4_kernel(
    const float4* __restrict__ x_re,
    const float4* __restrict__ x_im,
    const float4* __restrict__ h_re,
    const float4* __restrict__ h_im,
    const float4* __restrict__ window,
    float4* __restrict__ z_re,
    float4* __restrict__ z_im,
    float4* __restrict__ power,
    int64_t B, int64_t N4) {
    int64_t n4 = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t b = static_cast<int64_t>(blockIdx.y);
    if (n4 >= N4 || b >= B) return;

    int64_t off = b * N4 + n4;
    float4 xr = x_re[off];
    float4 xi = x_im[off];
    float4 hr = __ldg(&h_re[n4]);
    float4 hi = __ldg(&h_im[n4]);
    float4 w  = __ldg(&window[n4]);

    float4 zr, zi, pw;
    zr.x = (xr.x * hr.x + xi.x * hi.x) * w.x;
    zi.x = (xi.x * hr.x - xr.x * hi.x) * w.x;
    pw.x = zr.x * zr.x + zi.x * zi.x;

    zr.y = (xr.y * hr.y + xi.y * hi.y) * w.y;
    zi.y = (xi.y * hr.y - xr.y * hi.y) * w.y;
    pw.y = zr.y * zr.y + zi.y * zi.y;

    zr.z = (xr.z * hr.z + xi.z * hi.z) * w.z;
    zi.z = (xi.z * hr.z - xr.z * hi.z) * w.z;
    pw.z = zr.z * zr.z + zi.z * zi.z;

    zr.w = (xr.w * hr.w + xi.w * hi.w) * w.w;
    zi.w = (xi.w * hr.w - xr.w * hi.w) * w.w;
    pw.w = zr.w * zr.w + zi.w * zi.w;

    z_re[off] = zr;
    z_im[off] = zi;
    power[off] = pw;
}

__global__ void complex_matched_filter_scalar_kernel(
    const float* __restrict__ x_re,
    const float* __restrict__ x_im,
    const float* __restrict__ h_re,
    const float* __restrict__ h_im,
    const float* __restrict__ window,
    float* __restrict__ z_re,
    float* __restrict__ z_im,
    float* __restrict__ power,
    int64_t B, int64_t N) {
    int64_t n = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t b = static_cast<int64_t>(blockIdx.y);
    if (n >= N || b >= B) return;

    int64_t off = b * N + n;
    float xr = x_re[off];
    float xi = x_im[off];
    float hr = __ldg(&h_re[n]);
    float hi = __ldg(&h_im[n]);
    float w  = __ldg(&window[n]);

    float zr = (xr * hr + xi * hi) * w;
    float zi = (xi * hr - xr * hi) * w;
    z_re[off] = zr;
    z_im[off] = zi;
    power[off] = zr * zr + zi * zi;
}

extern "C" void launch_complex_matched_filter_power(
    const float* x_re, const float* x_im,
    const float* h_re, const float* h_im, const float* window,
    float* z_re, float* z_im, float* power,
    int64_t B, int64_t N, void* stream) {
    if (B <= 0 || N <= 0) return;
    int threads = 256;
    if ((N & 3) == 0) {
        int64_t N4 = N >> 2;
        dim3 grid(static_cast<unsigned>((N4 + threads - 1) / threads), static_cast<unsigned>(B));
        complex_matched_filter_vec4_kernel<<<grid, threads, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
            reinterpret_cast<const float4*>(x_re), reinterpret_cast<const float4*>(x_im),
            reinterpret_cast<const float4*>(h_re), reinterpret_cast<const float4*>(h_im),
            reinterpret_cast<const float4*>(window),
            reinterpret_cast<float4*>(z_re), reinterpret_cast<float4*>(z_im),
            reinterpret_cast<float4*>(power), B, N4);
    } else {
        dim3 grid(static_cast<unsigned>((N + threads - 1) / threads), static_cast<unsigned>(B));
        complex_matched_filter_scalar_kernel<<<grid, threads, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
            x_re, x_im, h_re, h_im, window, z_re, z_im, power, B, N);
    }
}
