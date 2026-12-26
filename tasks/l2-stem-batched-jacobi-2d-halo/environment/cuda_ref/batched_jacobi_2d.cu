// Reference SM90 CUDA implementation inspired by CUDA-CFD jacobi_2d.cu
// Batched 2D 9-point compact Laplacian Jacobi smoother with Dirichlet BC & fused L2 residual
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

namespace {

constexpr int kTileX = 32;
constexpr int kTileY = 8;

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffff, v, offset);
    }
    return v;
}

__global__ void batched_jacobi_9pt_kernel(
    const float* __restrict__ u,
    const float* __restrict__ rhs,
    float* __restrict__ u_new,
    float* __restrict__ res_sq,
    int32_t B,
    int32_t H,
    int32_t W,
    float omega) {
    const int32_t b = blockIdx.z;
    if (b >= B) return;

    const int32_t tx = threadIdx.x;
    const int32_t ty = threadIdx.y;
    const int32_t x = blockIdx.x * kTileX + tx;
    const int32_t y = blockIdx.y * kTileY + ty;

    const int64_t plane_stride = static_cast<int64_t>(H) * W;
    const float* u_b = u + b * plane_stride;
    const float* rhs_b = rhs + b * plane_stride;
    float* unew_b = u_new + b * plane_stride;

    __shared__ float smem[kTileY + 2][kTileX + 2];
    __shared__ float s_warp[kTileY];

    const int32_t base_x = blockIdx.x * kTileX - 1;
    const int32_t base_y = blockIdx.y * kTileY - 1;
    const int32_t linear_tid = ty * kTileX + tx;
    const int32_t total_smem = (kTileY + 2) * (kTileX + 2);
    for (int32_t idx = linear_tid; idx < total_smem; idx += kTileX * kTileY) {
        int32_t sy = idx / (kTileX + 2);
        int32_t sx = idx % (kTileX + 2);
        int32_t gy = base_y + sy;
        int32_t gx = base_x + sx;
        if (gy >= 0 && gy < H && gx >= 0 && gx < W) {
            smem[sy][sx] = u_b[static_cast<int64_t>(gy) * W + gx];
        } else {
            smem[sy][sx] = 0.0f;
        }
    }
    __syncthreads();

    float sq = 0.0f;
    if (y < H && x < W) {
        const float u_c = smem[ty + 1][tx + 1];
        float out_val = u_c;
        if (y >= 1 && y <= H - 2 && x >= 1 && x <= W - 2) {
            const float card = smem[ty][tx + 1] + smem[ty + 2][tx + 1] +
                               smem[ty + 1][tx] + smem[ty + 1][tx + 2];
            const float diag = smem[ty][tx] + smem[ty][tx + 2] +
                               smem[ty + 2][tx] + smem[ty + 2][tx + 2];
            const float u_jac = (4.0f * card + diag + rhs_b[static_cast<int64_t>(y) * W + x]) * 0.05f;
            out_val = (1.0f - omega) * u_c + omega * u_jac;
            const float diff = out_val - u_c;
            sq = diff * diff;
        }
        unew_b[static_cast<int64_t>(y) * W + x] = out_val;
    }

    float w_sum = warp_reduce_sum(sq);
    if (tx == 0) s_warp[ty] = w_sum;
    __syncthreads();

    if (ty == 0 && tx == 0) {
        float b_sum = 0.0f;
        #pragma unroll
        for (int i = 0; i < kTileY; ++i) b_sum += s_warp[i];
        if (b_sum != 0.0f) atomicAdd(&res_sq[b], b_sum);
    }
}

__global__ void finalize_sqrt_kernel(float* __restrict__ res, int32_t B) {
    int32_t b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b < B) {
        res[b] = sqrtf(res[b]);
    }
}

}  // namespace

extern "C" void launch_batched_jacobi_9pt_cuda(
    const float* u,
    const float* rhs,
    float* u_new,
    float* res_l2,
    int32_t B,
    int32_t H,
    int32_t W,
    float omega,
    cudaStream_t stream) {
    if (B <= 0) return;
    cudaMemsetAsync(res_l2, 0, static_cast<size_t>(B) * sizeof(float), stream);
    if (H > 0 && W > 0) {
        dim3 block(kTileX, kTileY, 1);
        dim3 grid((W + kTileX - 1) / kTileX, (H + kTileY - 1) / kTileY, B);
        batched_jacobi_9pt_kernel<<<grid, block, 0, stream>>>(u, rhs, u_new, res_l2, B, H, W, omega);
        int32_t f_threads = 64;
        finalize_sqrt_kernel<<<(B + f_threads - 1) / f_threads, f_threads, 0, stream>>>(res_l2, B);
    }
}
