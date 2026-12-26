#include <cuda_runtime.h>
#include <cstdint>
#include <cmath>

__device__ __forceinline__ float block_min_d(float val, float* smem_red, int tid, int D) {
    smem_red[tid] = val;
    __syncthreads();
    for (int s = D >> 1; s > 0; s >>= 1) {
        if (tid < s) {
            smem_red[tid] = fminf(smem_red[tid], smem_red[tid + s]);
        }
        __syncthreads();
    }
    return smem_red[0];
}

__device__ __forceinline__ void sgm_scanline(
    const float* __restrict__ cost_vol,
    float* __restrict__ agg_cost,
    int H, int W, int D,
    int y0, int x0, int dy, int dx, int len,
    float p1, float p2, bool overwrite,
    float* smem_prev, float* smem_red, int d)
{
    int y = y0;
    int x = x0;
    int off = (y * W + x) * D + d;
    float cur = cost_vol[off];
    if (overwrite) agg_cost[off] = cur;
    else agg_cost[off] += cur;

    smem_prev[d] = cur;
    float prev_min = block_min_d(cur, smem_red, d, D);
    __syncthreads();

    for (int step = 1; step < len; ++step) {
        y += dy;
        x += dx;
        off = (y * W + x) * D + d;
        float v0 = smem_prev[d];
        float v1 = (d > 0) ? (smem_prev[d - 1] + p1) : 1e30f;
        float v2 = (d + 1 < D) ? (smem_prev[d + 1] + p1) : 1e30f;
        float v3 = prev_min + p2;
        float m_best = fminf(fminf(v0, v1), fminf(v2, v3));
        cur = cost_vol[off] + m_best - prev_min;
        if (overwrite) agg_cost[off] = cur;
        else agg_cost[off] += cur;

        __syncthreads();
        smem_prev[d] = cur;
        prev_min = block_min_d(cur, smem_red, d, D);
        __syncthreads();
    }
}

__global__ void sgm_pass_horiz_kernel(
    const float* __restrict__ cost_vol, float* __restrict__ agg_cost,
    int H, int W, int D, float p1, float p2)
{
    extern __shared__ float smem[];
    float* smem_prev = smem;
    float* smem_red = smem + D;
    int y = blockIdx.x;
    int d = threadIdx.x;
    if (y >= H || d >= D) return;
    sgm_scanline(cost_vol, agg_cost, H, W, D, y, 0, 0, 1, W, p1, p2, true, smem_prev, smem_red, d);
    sgm_scanline(cost_vol, agg_cost, H, W, D, y, W - 1, 0, -1, W, p1, p2, false, smem_prev, smem_red, d);
}

__global__ void sgm_pass_vert_kernel(
    const float* __restrict__ cost_vol, float* __restrict__ agg_cost,
    int H, int W, int D, float p1, float p2)
{
    extern __shared__ float smem[];
    float* smem_prev = smem;
    float* smem_red = smem + D;
    int x = blockIdx.x;
    int d = threadIdx.x;
    if (x >= W || d >= D) return;
    sgm_scanline(cost_vol, agg_cost, H, W, D, 0, x, 1, 0, H, p1, p2, false, smem_prev, smem_red, d);
    sgm_scanline(cost_vol, agg_cost, H, W, D, H - 1, x, -1, 0, H, p1, p2, false, smem_prev, smem_red, d);
}

__global__ void sgm_pass_diag1_kernel(
    const float* __restrict__ cost_vol, float* __restrict__ agg_cost,
    int H, int W, int D, float p1, float p2)
{
    extern __shared__ float smem[];
    float* smem_prev = smem;
    float* smem_red = smem + D;
    int k = blockIdx.x;
    int d = threadIdx.x;
    if (k >= H + W - 1 || d >= D) return;
    // UL -> DR
    int y0 = (k < W) ? 0 : (k - W + 1);
    int x0 = (k < W) ? k : 0;
    int len = min(H - y0, W - x0);
    int y1 = y0 + len - 1;
    int x1 = x0 + len - 1;
    sgm_scanline(cost_vol, agg_cost, H, W, D, y0, x0, 1, 1, len, p1, p2, false, smem_prev, smem_red, d);
    sgm_scanline(cost_vol, agg_cost, H, W, D, y1, x1, -1, -1, len, p1, p2, false, smem_prev, smem_red, d);
}

__global__ void sgm_pass_diag2_kernel(
    const float* __restrict__ cost_vol, float* __restrict__ agg_cost,
    int H, int W, int D, float p1, float p2)
{
    extern __shared__ float smem[];
    float* smem_prev = smem;
    float* smem_red = smem + D;
    int k = blockIdx.x;
    int d = threadIdx.x;
    if (k >= H + W - 1 || d >= D) return;
    // UR -> DL
    int y0 = (k < W) ? 0 : (k - W + 1);
    int x0 = (k < W) ? k : (W - 1);
    int len = min(H - y0, x0 + 1);
    int y1 = y0 + len - 1;
    int x1 = x0 - (len - 1);
    sgm_scanline(cost_vol, agg_cost, H, W, D, y0, x0, 1, -1, len, p1, p2, false, smem_prev, smem_red, d);
    sgm_scanline(cost_vol, agg_cost, H, W, D, y1, x1, -1, 1, len, p1, p2, false, smem_prev, smem_red, d);
}

extern "C" void launch_sgm_8dir_stereo_cost_dp(
    const float* cost_vol, float* agg_cost,
    int H, int W, int D, float p1, float p2, void* stream)
{
    cudaStream_t st = (cudaStream_t)stream;
    size_t smem_bytes = (size_t)2 * D * sizeof(float);
    sgm_pass_horiz_kernel<<<H, D, smem_bytes, st>>>(cost_vol, agg_cost, H, W, D, p1, p2);
    sgm_pass_vert_kernel<<<W, D, smem_bytes, st>>>(cost_vol, agg_cost, H, W, D, p1, p2);
    sgm_pass_diag1_kernel<<<H + W - 1, D, smem_bytes, st>>>(cost_vol, agg_cost, H, W, D, p1, p2);
    sgm_pass_diag2_kernel<<<H + W - 1, D, smem_bytes, st>>>(cost_vol, agg_cost, H, W, D, p1, p2);
}
