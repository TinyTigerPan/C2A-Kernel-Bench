#include <cuda_runtime.h>
#include <torch/extension.h>
#include <cmath>
#include <cstdint>

__device__ __forceinline__ void bspline4_weights(float u, float w[4]) {
    float u2 = u * u;
    float u3 = u2 * u;
    float om = 1.0f - u;
    constexpr float inv6 = 1.0f / 6.0f;
    w[0] = (om * om * om) * inv6;
    w[1] = (3.0f * u3 - 6.0f * u2 + 4.0f) * inv6;
    w[2] = (-3.0f * u3 + 3.0f * u2 + 3.0f * u + 1.0f) * inv6;
    w[3] = u3 * inv6;
}

__device__ __forceinline__ int wrap_mod(int i, int Ng) {
    int r = i % Ng;
    return r < 0 ? r + Ng : r;
}

__global__ void pme_bspline_spread_kernel(
    const float* __restrict__ coords,
    const float* __restrict__ charges,
    float* __restrict__ grid,
    int64_t M, int Ng) {
    int64_t m = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= M) return;

    float q = charges[m];
    if (q == 0.0f) return;

    float cx = coords[m * 3 + 0];
    float cy = coords[m * 3 + 1];
    float cz = coords[m * 3 + 2];

    float fx = floorf(cx);
    float fy = floorf(cy);
    float fz = floorf(cz);

    int ix0 = wrap_mod((int)fx, Ng);
    int iy0 = wrap_mod((int)fy, Ng);
    int iz0 = wrap_mod((int)fz, Ng);

    float wx[4], wy[4], wz[4];
    bspline4_weights(cx - fx, wx);
    bspline4_weights(cy - fy, wy);
    bspline4_weights(cz - fz, wz);

    int Ng2 = Ng * Ng;
    int ix[4], iy[4], iz[4];
    #pragma unroll
    for (int d = 0; d < 4; ++d) {
        int a = ix0 + d; ix[d] = (a >= Ng) ? (a - Ng) : a;
        int b = iy0 + d; iy[d] = (b >= Ng) ? (b - Ng) : b;
        int c = iz0 + d; iz[d] = (c >= Ng) ? (c - Ng) : c;
    }

    #pragma unroll
    for (int dx = 0; dx < 4; ++dx) {
        float qx = q * wx[dx];
        int xoff = ix[dx] * Ng2;
        #pragma unroll
        for (int dy = 0; dy < 4; ++dy) {
            float qxy = qx * wy[dy];
            int xyoff = xoff + iy[dy] * Ng;
            #pragma unroll
            for (int dz = 0; dz < 4; ++dz) {
                atomicAdd(&grid[xyoff + iz[dz]], qxy * wz[dz]);
            }
        }
    }
}

torch::Tensor pme_bspline_spread_cuda(
    torch::Tensor coords,
    torch::Tensor charges,
    int64_t grid_size) {
    int64_t M = coords.size(0);
    int Ng = (int)grid_size;
    auto grid = torch::zeros({Ng, Ng, Ng}, coords.options());
    if (M == 0) return grid;
    int threads = 256;
    int blocks = (int)((M + threads - 1) / threads);
    pme_bspline_spread_kernel<<<blocks, threads>>>(
        coords.data_ptr<float>(),
        charges.data_ptr<float>(),
        grid.data_ptr<float>(),
        M, Ng);
    return grid;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("pme_bspline_spread", &pme_bspline_spread_cuda, "PME B-Spline Order-4 Charge Spreading CUDA");
}
