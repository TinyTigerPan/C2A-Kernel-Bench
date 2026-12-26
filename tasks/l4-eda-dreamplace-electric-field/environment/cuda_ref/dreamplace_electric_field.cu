#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

// Native CUDA sm_90 DREAMPlace Weighted-Average Wirelength Gradient + 2D Cell-to-Bin Density Map
// Inspired by limbo018/DREAMPlace (weighted_average_wirelength_cuda_merged_kernel.cu & electric_density_map_cuda_kernel.cu)

__global__ void dreamplace_wa_wirelength_kernel(
    const float* __restrict__ pin_x,
    const float* __restrict__ pin_y,
    const int32_t* __restrict__ net_ptr,
    const float* __restrict__ net_weight,
    float* __restrict__ grad_x,
    float* __restrict__ grad_y,
    int N_nets,
    float inv_gamma)
{
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= N_nets) return;

    int start = net_ptr[n];
    int end = net_ptr[n + 1];
    int deg = end - start;
    if (deg <= 1) {
        if (deg == 1) {
            grad_x[start] = 0.0f;
            grad_y[start] = 0.0f;
        }
        return;
    }

    float w = net_weight[n];

    // X axis
    float xmax = pin_x[start], xmin = xmax;
    float ymax = pin_y[start], ymin = ymax;
    for (int p = start + 1; p < end; ++p) {
        float xv = pin_x[p];
        float yv = pin_y[p];
        if (xv > xmax) xmax = xv;
        if (xv < xmin) xmin = xv;
        if (yv > ymax) ymax = yv;
        if (yv < ymin) ymin = yv;
    }

    float x_sp = 0.0f, x_xp = 0.0f, x_sm = 0.0f, x_xm = 0.0f;
    float y_sp = 0.0f, y_xp = 0.0f, y_sm = 0.0f, y_xm = 0.0f;
    for (int p = start; p < end; ++p) {
        float xv = pin_x[p];
        float ep = expf((xv - xmax) * inv_gamma);
        float em = expf((xmin - xv) * inv_gamma);
        x_sp += ep; x_xp += xv * ep;
        x_sm += em; x_xm += xv * em;

        float yv = pin_y[p];
        float yep = expf((yv - ymax) * inv_gamma);
        float yem = expf((ymin - yv) * inv_gamma);
        y_sp += yep; y_xp += yv * yep;
        y_sm += yem; y_xm += yv * yem;
    }

    float x_inv_sp = 1.0f / x_sp, x_ap = x_xp * x_inv_sp;
    float x_inv_sm = 1.0f / x_sm, x_bm = x_xm * x_inv_sm;
    float y_inv_sp = 1.0f / y_sp, y_ap = y_xp * y_inv_sp;
    float y_inv_sm = 1.0f / y_sm, y_bm = y_xm * y_inv_sm;

    for (int p = start; p < end; ++p) {
        float xv = pin_x[p];
        float ep = expf((xv - xmax) * inv_gamma);
        float em = expf((xmin - xv) * inv_gamma);
        float gx = (ep * x_inv_sp) * (1.0f + (xv - x_ap) * inv_gamma)
                 - (em * x_inv_sm) * (1.0f - (xv - x_bm) * inv_gamma);
        grad_x[p] = w * gx;

        float yv = pin_y[p];
        float yep = expf((yv - ymax) * inv_gamma);
        float yem = expf((ymin - yv) * inv_gamma);
        float gy = (yep * y_inv_sp) * (1.0f + (yv - y_ap) * inv_gamma)
                 - (yem * y_inv_sm) * (1.0f - (yv - y_bm) * inv_gamma);
        grad_y[p] = w * gy;
    }
}

__global__ void dreamplace_density_map_kernel(
    const float* __restrict__ cell_x,
    const float* __restrict__ cell_y,
    const float* __restrict__ cell_w,
    const float* __restrict__ cell_h,
    float* __restrict__ density_map,
    int N_cells,
    float bin_w, float bin_h,
    float inv_bin_w, float inv_bin_h,
    int num_bins_x, int num_bins_y)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= N_cells) return;

    float x0 = cell_x[c];
    float y0 = cell_y[c];
    float x1 = x0 + cell_w[c];
    float y1 = y0 + cell_h[c];

    int bx0 = max(0, (int)floorf(x0 * inv_bin_w));
    int bx1 = min(num_bins_x - 1, (int)floorf(x1 * inv_bin_w));
    int by0 = max(0, (int)floorf(y0 * inv_bin_h));
    int by1 = min(num_bins_y - 1, (int)floorf(y1 * inv_bin_h));

    for (int by = by0; by <= by1; ++by) {
        float blo_y = by * bin_h;
        float bhi_y = (by + 1) * bin_h;
        float oy = fminf(y1, bhi_y) - fmaxf(y0, blo_y);
        if (oy <= 0.0f) continue;
        float* row = density_map + by * num_bins_x;
        for (int bx = bx0; bx <= bx1; ++bx) {
            float blo_x = bx * bin_w;
            float bhi_x = (bx + 1) * bin_w;
            float ox = fminf(x1, bhi_x) - fmaxf(x0, blo_x);
            if (ox > 0.0f) {
                atomicAdd(row + bx, ox * oy);
            }
        }
    }
}

extern "C" void launch_dreamplace_electric_field(
    const float* pin_x, const float* pin_y,
    const int32_t* net_ptr, const float* net_weight,
    float* grad_x, float* grad_y,
    int N_nets, float gamma,
    const float* cell_x, const float* cell_y,
    const float* cell_w, const float* cell_h,
    float* density_map,
    int N_cells, float bin_w, float bin_h,
    int num_bins_x, int num_bins_y,
    cudaStream_t stream)
{
    cudaMemsetAsync(density_map, 0, (size_t)num_bins_x * num_bins_y * sizeof(float), stream);
    int threads = 256;
    if (N_nets > 0) {
        int blocks = (N_nets + threads - 1) / threads;
        dreamplace_wa_wirelength_kernel<<<blocks, threads, 0, stream>>>(
            pin_x, pin_y, net_ptr, net_weight, grad_x, grad_y, N_nets, 1.0f / gamma);
    }
    if (N_cells > 0) {
        int blocks = (N_cells + threads - 1) / threads;
        dreamplace_density_map_kernel<<<blocks, threads, 0, stream>>>(
            cell_x, cell_y, cell_w, cell_h, density_map, N_cells,
            bin_w, bin_h, 1.0f / bin_w, 1.0f / bin_h, num_bins_x, num_bins_y);
    }
}
