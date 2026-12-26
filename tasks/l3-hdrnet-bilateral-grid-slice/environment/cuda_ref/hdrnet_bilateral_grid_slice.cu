#include <cuda_runtime.h>
#include <cstdint>
#include <cmath>

__global__ void hdrnet_bilateral_grid_slice_kernel(
    const float* __restrict__ grid,   // [B, 12, D_g, H_g, W_g]
    const float* __restrict__ guide,  // [B, H, W]
    const float* __restrict__ img,    // [B, 3, H, W]
    float* __restrict__ out,          // [B, 3, H, W]
    int B, int D_g, int H_g, int W_g, int H, int W)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int HW = H * W;
    int total = B * HW;
    if (idx >= total) return;

    int b = idx / HW;
    int rem = idx % HW;
    int y = rem / W;
    int x = rem % W;

    float gx = ((float)x + 0.5f) * (float)W_g / (float)W - 0.5f;
    float gy = ((float)y + 0.5f) * (float)H_g / (float)H - 0.5f;
    float gval = fminf(fmaxf(guide[b * HW + rem], 0.0f), 1.0f);
    float gz = gval * (float)D_g - 0.5f;

    int fx = (int)floorf(gx);
    int fy = (int)floorf(gy);
    int fz = (int)floorf(gz);

    float wx1 = gx - (float)fx;
    float wx0 = 1.0f - wx1;
    float wy1 = gy - (float)fy;
    float wy0 = 1.0f - wy1;
    float wz1 = gz - (float)fz;
    float wz0 = 1.0f - wz1;

    int x0 = fx < 0 ? 0 : (fx >= W_g ? W_g - 1 : fx);
    int x1 = (fx + 1) < 0 ? 0 : ((fx + 1) >= W_g ? W_g - 1 : (fx + 1));
    int y0 = fy < 0 ? 0 : (fy >= H_g ? H_g - 1 : fy);
    int y1 = (fy + 1) < 0 ? 0 : ((fy + 1) >= H_g ? H_g - 1 : (fy + 1));
    int z0 = fz < 0 ? 0 : (fz >= D_g ? D_g - 1 : fz);
    int z1 = (fz + 1) < 0 ? 0 : ((fz + 1) >= D_g ? D_g - 1 : (fz + 1));

    float w000 = wz0 * wy0 * wx0;
    float w001 = wz0 * wy0 * wx1;
    float w010 = wz0 * wy1 * wx0;
    float w011 = wz0 * wy1 * wx1;
    float w100 = wz1 * wy0 * wx0;
    float w101 = wz1 * wy0 * wx1;
    float w110 = wz1 * wy1 * wx0;
    float w111 = wz1 * wy1 * wx1;

    int stride_c = D_g * H_g * W_g;
    int base_b = b * 12 * stride_c;
    int off000 = (z0 * H_g + y0) * W_g + x0;
    int off001 = (z0 * H_g + y0) * W_g + x1;
    int off010 = (z0 * H_g + y1) * W_g + x0;
    int off011 = (z0 * H_g + y1) * W_g + x1;
    int off100 = (z1 * H_g + y0) * W_g + x0;
    int off101 = (z1 * H_g + y0) * W_g + x1;
    int off110 = (z1 * H_g + y1) * W_g + x0;
    int off111 = (z1 * H_g + y1) * W_g + x1;

    float r = img[(b * 3 + 0) * HW + rem];
    float g = img[(b * 3 + 1) * HW + rem];
    float bl = img[(b * 3 + 2) * HW + rem];

    #pragma unroll
    for (int oc = 0; oc < 3; ++oc) {
        float coeffs[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float* gc = grid + base_b + (oc * 4 + k) * stride_c;
            coeffs[k] = gc[off000] * w000 + gc[off001] * w001
                      + gc[off010] * w010 + gc[off011] * w011
                      + gc[off100] * w100 + gc[off101] * w101
                      + gc[off110] * w110 + gc[off111] * w111;
        }
        out[(b * 3 + oc) * HW + rem] = coeffs[0] * r + coeffs[1] * g + coeffs[2] * bl + coeffs[3];
    }
}

extern "C" void launch_hdrnet_bilateral_grid_slice(
    const float* grid, const float* guide, const float* img, float* out,
    int B, int D_g, int H_g, int W_g, int H, int W, void* stream)
{
    int total = B * H * W;
    int threads = 256;
    int blocks = (total + threads - 1) / threads;
    hdrnet_bilateral_grid_slice_kernel<<<blocks, threads, 0, (cudaStream_t)stream>>>(
        grid, guide, img, out, B, D_g, H_g, W_g, H, W);
}
