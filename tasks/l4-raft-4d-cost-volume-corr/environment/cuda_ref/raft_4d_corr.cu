#include <cuda_runtime.h>
#include <torch/extension.h>
#include <cmath>
#include <cstdint>

// 1 block of 128 threads per (pixel, level):
// - loads fmap1[b,y,x,:] into shared memory (pre-scaled by 1/sqrt(C))
// - each thread tid < (K+1)*(K+1) computes one integer grid dot product dot(f1, f2[gy, gx])
// - then threads tid < K*K combine the 2x2 bilinear stencil and write corr[b,y,x,lvl*P + tid]
__global__ void raft_4d_cost_volume_corr_kernel(
    const float* __restrict__ fmap1,
    const float* __restrict__ f2_0,
    const float* __restrict__ f2_1,
    const float* __restrict__ f2_2,
    const float* __restrict__ f2_3,
    const float* __restrict__ coords,
    float* __restrict__ corr,
    int B, int H, int W, int C, int radius) {
    int K = 2 * radius + 1;
    int P = K * K;
    int Kp1 = K + 1;
    int grid_n = Kp1 * Kp1;

    int64_t bid = blockIdx.x;
    int lvl = (int)(bid & 3);
    int64_t pix = bid >> 2;
    int64_t total_pix = (int64_t)B * H * W;
    if (pix >= total_pix) return;

    int b = (int)(pix / ((int64_t)H * W));

    extern __shared__ float smem[];
    float* s_f1 = smem;            // C floats
    float* s_grid = smem + C;      // Kp1*Kp1 floats

    float inv_sqrt_c = rsqrtf((float)C);
    const float* f1_g = fmap1 + pix * C;
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        s_f1[c] = f1_g[c] * inv_sqrt_c;
    }
    __syncthreads();

    const float* pyrs[4] = {f2_0, f2_1, f2_2, f2_3};
    int Hs[4] = {H, H >> 1, H >> 2, H >> 3};
    int Ws[4] = {W, W >> 1, W >> 2, W >> 3};
    float scales[4] = {1.0f, 0.5f, 0.25f, 0.125f};

    float cx = coords[pix * 2 + 0] * scales[lvl];
    float cy = coords[pix * 2 + 1] * scales[lvl];
    float flx = floorf(cx);
    float fly = floorf(cy);
    int x0_base = (int)flx - radius;
    int y0_base = (int)fly - radius;
    float fx = cx - flx;
    float fy = cy - fly;

    const float* f2 = pyrs[lvl];
    int Hl = Hs[lvl];
    int Wl = Ws[lvl];

    for (int idx = threadIdx.x; idx < grid_n; idx += blockDim.x) {
        int iy = idx / Kp1;
        int ix = idx % Kp1;
        int gy = y0_base + iy;
        int gx = x0_base + ix;
        float sum = 0.0f;
        if (gy >= 0 && gy < Hl && gx >= 0 && gx < Wl) {
            const float* p2 = f2 + (((int64_t)b * Hl + gy) * Wl + gx) * C;
            #pragma unroll 4
            for (int c = 0; c < C; ++c) {
                sum += s_f1[c] * p2[c];
            }
        }
        s_grid[idx] = sum;
    }
    __syncthreads();

    float w00 = (1.0f - fy) * (1.0f - fx);
    float w01 = (1.0f - fy) * fx;
    float w10 = fy * (1.0f - fx);
    float w11 = fy * fx;
    float* out_lvl = corr + pix * (4 * P) + lvl * P;

    for (int idx = threadIdx.x; idx < P; idx += blockDim.x) {
        int dy = idx / K;
        int dx = idx % K;
        out_lvl[idx] = w00 * s_grid[dy * Kp1 + dx]
                     + w01 * s_grid[dy * Kp1 + dx + 1]
                     + w10 * s_grid[(dy + 1) * Kp1 + dx]
                     + w11 * s_grid[(dy + 1) * Kp1 + dx + 1];
    }
}

torch::Tensor raft_4d_cost_volume_corr_cuda(
    torch::Tensor fmap1,
    torch::Tensor f2_0,
    torch::Tensor f2_1,
    torch::Tensor f2_2,
    torch::Tensor f2_3,
    torch::Tensor coords,
    int64_t radius) {
    int B = fmap1.size(0);
    int H = fmap1.size(1);
    int W = fmap1.size(2);
    int C = fmap1.size(3);
    int K = 2 * (int)radius + 1;
    int P = K * K;
    int Kp1 = K + 1;
    auto out = torch::empty({B, H, W, 4 * P}, fmap1.options());
    int64_t total_pix = (int64_t)B * H * W;
    if (total_pix == 0) return out;
    int threads = 128;
    int blocks = (int)(total_pix * 4);
    size_t smem_bytes = (size_t)(C + Kp1 * Kp1) * sizeof(float);
    raft_4d_cost_volume_corr_kernel<<<blocks, threads, smem_bytes>>>(
        fmap1.data_ptr<float>(),
        f2_0.data_ptr<float>(),
        f2_1.data_ptr<float>(),
        f2_2.data_ptr<float>(),
        f2_3.data_ptr<float>(),
        coords.data_ptr<float>(),
        out.data_ptr<float>(),
        B, H, W, C, (int)radius);
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("raft_4d_cost_volume_corr", &raft_4d_cost_volume_corr_cuda, "RAFT 4D Cost Volume Corr CUDA");
}
