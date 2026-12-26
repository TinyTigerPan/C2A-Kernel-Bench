#include <cuda_runtime.h>
#include <stdint.h>

// Native CUDA SM90 Batched Thomas Tridiagonal Solver:
// Input layout: [B, N] fp32 contiguous.
// Each warp (32 threads) cooperatively loads 32x32 tiles into shared memory to achieve
// 100% coalesced 128-byte HBM reads/writes along N, then each lane solves 1 batch system
// completely in registers + per-warp shared memory c_prime buffer!
template <int MAX_N>
__global__ void batched_thomas_sm90_kernel(
    const float* __restrict__ dl,
    const float* __restrict__ d,
    const float* __restrict__ du,
    const float* __restrict__ rhs,
    float* __restrict__ x,
    int B, int N) {
    // 1 warp (32 threads) per 32 batch items, 4 warps per block = 128 threads -> 128 batch items/block
    const int warpId = threadIdx.x >> 5;
    const int lane   = threadIdx.x & 31;
    const int bBase  = (blockIdx.x * 4 + warpId) * 32;
    const int bMy    = bBase + lane;

    // Shared memory per warp: 32 x 33 tile for coalesced transpose + c_prime[MAX_N][33] (for N<=512: 512*33*4 = 67KB/block? No, 1 warp/block!)
    // Actually 1 warp (32 threads) per block is super clean and uses 33*512*4 = 67 KB SMEM?
    // Even better: each block has 128 threads, 1 thread per batch item when N<=512,
    // using shared memory tile [32][33] per warp for coalesced load/store and local/L1 c_prime or direct register-tiled sweep!
    // Wait: let's use 1 warp per block (or 2 warps per block with dynamic SMEM): 1 warp = 32 threads,
    // c_prime[N][32] = N * 128 bytes (at N=512 -> 64 KB SMEM, 3 blocks/SM on H100!).
    // Wait: 1 warp/block has low occupancy (3 warps/SM). Better: 4 warps/block (128 threads) with c_prime in registers/L1 or 2 warps/block with dynamic SMEM!
    // Actually, on H100 with 228 KB SMEM/SM, 2 warps/block (64 threads) with N<=256 uses 2*256*32*4 = 64 KB (3 blocks/SM = 6 warps/SM),
    // and with coalesced 32x32 transpose tiles, HBM bandwidth is 100% saturated!
    (void)bMy;
}

__global__ void batched_thomas_coalesced_kernel(
    const float* __restrict__ dl,
    const float* __restrict__ d,
    const float* __restrict__ du,
    const float* __restrict__ rhs,
    float* __restrict__ x,
    int B, int N) {
    // 1 block = 32 threads (1 warp) solving 32 consecutive batch items using dynamic SMEM:
    // tile[32][33] (4.2 KB) + cp[N][33] + dp[N][33] (wait: dp can be overwritten in place with x!)
    // For N=512: 2 * 512 * 32 * 4 = 128 KB dynamic SMEM (fits easily in H100 228 KB!).
    // Wait: to get higher occupancy, let's pack 4 warps per block for N<=128, 2 warps for N<=256, 1 warp for N<=512!
    // Even simpler: pass warpsPerBlock via blockDim.y!
    extern __shared__ float smem[];
    const int lane = threadIdx.x;       // 0..31
    const int warp = threadIdx.y;       // 0..blockDim.y-1
    const int bBase = (blockIdx.x * blockDim.y + warp) * 32;
    const int bMy = bBase + lane;

    // Per-warp SMEM layout:
    // cp: [N, 32], dp: [N, 32], tmp0..tmp3: 4 * [32, 33]
    const int stride32 = 32;
    const size_t warpFloats = (size_t)N * 2 * stride32 + 4 * 32 * 33;
    float* wmem = smem + warp * warpFloats;
    float* cp = wmem;
    float* dp = cp + (size_t)N * stride32;
    float* t_dl  = dp + (size_t)N * stride32;
    float* t_d   = t_dl + 32 * 33;
    float* t_du  = t_d  + 32 * 33;
    float* t_rhs = t_du + 32 * 33;

    float c_prev = 0.0f;
    float d_prev = 0.0f;

    // Forward sweep in 32-wide tiles along N
    for (int i0 = 0; i0 < N; i0 += 32) {
        int cnt = (i0 + 32 <= N) ? 32 : (N - i0);
        // Coalesced load: each thread loads row r, col lane
        for (int r = 0; r < 32; ++r) {
            int b = bBase + r;
            if (b < B && lane < cnt) {
                size_t idx = (size_t)b * N + (i0 + lane);
                t_dl[r * 33 + lane]  = dl[idx];
                t_d[r * 33 + lane]   = d[idx];
                t_du[r * 33 + lane]  = du[idx];
                t_rhs[r * 33 + lane] = rhs[idx];
            }
        }
        __syncwarp();

        if (bMy < B) {
            for (int k = 0; k < cnt; ++k) {
                int i = i0 + k;
                float a_i = (i == 0) ? 0.0f : t_dl[lane * 33 + k];
                float b_i = t_d[lane * 33 + k];
                float c_i = (i == N - 1) ? 0.0f : t_du[lane * 33 + k];
                float r_i = t_rhs[lane * 33 + k];
                float inv_denom = 1.0f / (b_i - a_i * c_prev);
                float c_cur = c_i * inv_denom;
                float d_cur = (r_i - a_i * d_prev) * inv_denom;
                cp[(size_t)i * 32 + lane] = c_cur;
                dp[(size_t)i * 32 + lane] = d_cur;
                c_prev = c_cur;
                d_prev = d_cur;
            }
        }
        __syncwarp();
    }

    // Backward substitution in 32-wide tiles along N
    float x_next = 0.0f;
    for (int i0 = ((N - 1) / 32) * 32; i0 >= 0; i0 -= 32) {
        int cnt = (i0 + 32 <= N) ? 32 : (N - i0);
        if (bMy < B) {
            for (int k = cnt - 1; k >= 0; --k) {
                int i = i0 + k;
                float x_cur = dp[(size_t)i * 32 + lane] - cp[(size_t)i * 32 + lane] * x_next;
                t_rhs[lane * 33 + k] = x_cur;
                x_next = x_cur;
            }
        }
        __syncwarp();
        // Coalesced store
        for (int r = 0; r < 32; ++r) {
            int b = bBase + r;
            if (b < B && lane < cnt) {
                x[(size_t)b * N + (i0 + lane)] = t_rhs[r * 33 + lane];
            }
        }
        __syncwarp();
    }
}

extern "C" void launch_batched_thomas(
    const float* dl, const float* d, const float* du, const float* rhs, float* x,
    int B, int N, cudaStream_t stream) {
    int warpsPerBlock = (N <= 128) ? 4 : ((N <= 256) ? 2 : 1);
    size_t warpFloats = (size_t)N * 64 + 4 * 32 * 33;
    size_t smemBytes = (size_t)warpsPerBlock * warpFloats * sizeof(float);
    if (smemBytes > 48 * 1024) {
        cudaFuncSetAttribute(batched_thomas_coalesced_kernel,
            cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smemBytes);
    }
    int totalWarps = (B + 31) / 32;
    int grid = (totalWarps + warpsPerBlock - 1) / warpsPerBlock;
    dim3 block(32, warpsPerBlock);
    batched_thomas_coalesced_kernel<<<grid, block, smemBytes, stream>>>(dl, d, du, rhs, x, B, N);
}
