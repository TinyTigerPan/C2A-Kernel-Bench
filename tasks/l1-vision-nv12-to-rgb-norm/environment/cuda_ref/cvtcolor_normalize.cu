// Reference SM90 CUDA kernel for Fused NV12 -> BT.709 RGB + Channel Normalize (FP16 NCHW)
// Inspired by NVIDIA DALI / CV-CUDA cvtcolor_normalize.cu
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <cmath>

__global__ void nv12_to_rgb_norm_kernel(
    const uint8_t* __restrict__ y_plane,
    const uint8_t* __restrict__ uv_plane,
    const float* __restrict__ mean,
    const float* __restrict__ inv_std,
    __half* __restrict__ out,
    int64_t B, int64_t H, int64_t W) {
    int64_t half_w = W >> 1;
    int64_t half_h = H >> 1;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total_blocks = B * half_h * half_w;
    if (idx >= total_blocks) return;

    int64_t w2 = idx % half_w;
    int64_t tmp = idx / half_w;
    int64_t h2 = tmp % half_h;
    int64_t b = tmp / half_h;

    int64_t h = h2 << 1;
    int64_t w = w2 << 1;

    int64_t uv_off = (b * half_h + h2) * W + w;
    uchar2 uv = *reinterpret_cast<const uchar2*>(uv_plane + uv_off);
    constexpr float INV255 = 1.0f / 255.0f;
    float u = static_cast<float>(uv.x) * INV255 - 0.5f;
    float v = static_cast<float>(uv.y) * INV255 - 0.5f;

    float rv  = 1.5748f * v;
    float guv = -0.1873f * u - 0.4681f * v;
    float bu  = 1.8556f * u;

    float m0 = __ldg(&mean[0]), m1 = __ldg(&mean[1]), m2 = __ldg(&mean[2]);
    float is0 = __ldg(&inv_std[0]), is1 = __ldg(&inv_std[1]), is2 = __ldg(&inv_std[2]);

    int64_t plane_stride = H * W;
    int64_t out_b_base = b * 3 * plane_stride;

    #pragma unroll
    for (int dh = 0; dh < 2; ++dh) {
        int64_t row_off = (h + dh) * W + w;
        uchar2 yy = *reinterpret_cast<const uchar2*>(y_plane + b * plane_stride + row_off);
        float y0 = static_cast<float>(yy.x) * INV255;
        float y1 = static_cast<float>(yy.y) * INV255;

        float r0 = (fminf(fmaxf(y0 + rv, 0.0f), 1.0f) - m0) * is0;
        float r1 = (fminf(fmaxf(y1 + rv, 0.0f), 1.0f) - m0) * is0;
        float g0 = (fminf(fmaxf(y0 + guv, 0.0f), 1.0f) - m1) * is1;
        float g1 = (fminf(fmaxf(y1 + guv, 0.0f), 1.0f) - m1) * is1;
        float b0 = (fminf(fmaxf(y0 + bu, 0.0f), 1.0f) - m2) * is2;
        float b1 = (fminf(fmaxf(y1 + bu, 0.0f), 1.0f) - m2) * is2;

        *reinterpret_cast<__half2*>(out + out_b_base + 0 * plane_stride + row_off) = __floats2half2_rn(r0, r1);
        *reinterpret_cast<__half2*>(out + out_b_base + 1 * plane_stride + row_off) = __floats2half2_rn(g0, g1);
        *reinterpret_cast<__half2*>(out + out_b_base + 2 * plane_stride + row_off) = __floats2half2_rn(b0, b1);
    }
}

extern "C" void launch_nv12_to_rgb_norm(
    const uint8_t* y_plane, const uint8_t* uv_plane,
    const float* mean, const float* inv_std,
    void* out, int64_t B, int64_t H, int64_t W, void* stream) {
    int64_t total_blocks = B * (H >> 1) * (W >> 1);
    if (total_blocks <= 0) return;
    int threads = 256;
    int blocks = static_cast<int>((total_blocks + threads - 1) / threads);
    nv12_to_rgb_norm_kernel<<<blocks, threads, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        y_plane, uv_plane, mean, inv_std, reinterpret_cast<__half*>(out), B, H, W);
}
