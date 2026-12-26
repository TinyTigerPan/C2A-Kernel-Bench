#include <cuda_runtime.h>
#include <cstdint>
#include <cmath>

__global__ void softsplat_accum_kernel(
    const float* __restrict__ img,
    const float* __restrict__ flow,
    const float* __restrict__ metric,
    float* __restrict__ ws_num,
    float* __restrict__ ws_den,
    int B, int C, int H, int W)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int HW = H * W;
    int total = B * HW;
    if (idx >= total) return;

    int b = idx / HW;
    int rem = idx % HW;
    int y = rem / W;
    int x = rem % W;

    float dx = flow[(b * 2 + 0) * HW + rem];
    float dy = flow[(b * 2 + 1) * HW + rem];
    float fx = (float)x + dx;
    float fy = (float)y + dy;
    if (!isfinite(fx) || !isfinite(fy)) return;

    float z = metric[b * HW + rem];
    z = fminf(fmaxf(z, -20.0f), 20.0f);
    float ez = expf(z);

    int x0 = (int)floorf(fx);
    int y0 = (int)floorf(fy);
    int x1 = x0 + 1;
    int y1 = y0 + 1;

    float wx1 = fx - (float)x0;
    float wx0 = 1.0f - wx1;
    float wy1 = fy - (float)y0;
    float wy0 = 1.0f - wy1;

    float w00 = wx0 * wy0 * ez;
    float w01 = wx1 * wy0 * ez;
    float w10 = wx0 * wy1 * ez;
    float w11 = wx1 * wy1 * ez;

    bool v00 = (x0 >= 0 && x0 < W && y0 >= 0 && y0 < H);
    bool v01 = (x1 >= 0 && x1 < W && y0 >= 0 && y0 < H);
    bool v10 = (x0 >= 0 && x0 < W && y1 >= 0 && y1 < H);
    bool v11 = (x1 >= 0 && x1 < W && y1 >= 0 && y1 < H);

    int o00 = y0 * W + x0;
    int o01 = y0 * W + x1;
    int o10 = y1 * W + x0;
    int o11 = y1 * W + x1;

    if (v00) atomicAdd(&ws_den[b * HW + o00], w00);
    if (v01) atomicAdd(&ws_den[b * HW + o01], w01);
    if (v10) atomicAdd(&ws_den[b * HW + o10], w10);
    if (v11) atomicAdd(&ws_den[b * HW + o11], w11);

    for (int c = 0; c < C; ++c) {
        int c_off = (b * C + c) * HW;
        float val = img[c_off + rem];
        if (v00) atomicAdd(&ws_num[c_off + o00], val * w00);
        if (v01) atomicAdd(&ws_num[c_off + o01], val * w01);
        if (v10) atomicAdd(&ws_num[c_off + o10], val * w10);
        if (v11) atomicAdd(&ws_num[c_off + o11], val * w11);
    }
}

__global__ void softsplat_norm_kernel(
    const float* __restrict__ ws_num,
    const float* __restrict__ ws_den,
    float* __restrict__ out,
    int B, int C, int H, int W)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int HW = H * W;
    int total = B * C * HW;
    if (idx >= total) return;

    int rem = idx % HW;
    int bc = idx / HW;
    int b = bc / C;
    float d = ws_den[b * HW + rem];
    out[idx] = (d == 0.0f) ? 0.0f : (ws_num[idx] / (d + 1e-7f));
}

extern "C" void launch_video_softmax_splat_warp(
    const float* img, const float* flow, const float* metric,
    float* out, float* ws_num, float* ws_den,
    int B, int C, int H, int W, void* stream)
{
    cudaStream_t st = (cudaStream_t)stream;
    int HW = H * W;
    cudaMemsetAsync(ws_num, 0, (size_t)B * C * HW * sizeof(float), st);
    cudaMemsetAsync(ws_den, 0, (size_t)B * HW * sizeof(float), st);
    int threads = 256;
    int blocks1 = (B * HW + threads - 1) / threads;
    softsplat_accum_kernel<<<blocks1, threads, 0, st>>>(
        img, flow, metric, ws_num, ws_den, B, C, H, W);
    int blocks2 = (B * C * HW + threads - 1) / threads;
    softsplat_norm_kernel<<<blocks2, threads, 0, st>>>(
        ws_num, ws_den, out, B, C, H, W);
}
