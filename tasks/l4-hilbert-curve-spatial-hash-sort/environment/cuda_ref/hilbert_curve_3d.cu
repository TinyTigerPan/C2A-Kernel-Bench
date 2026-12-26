#include <cuda_runtime.h>
#include <cstdint>
#include <cmath>

__device__ __forceinline__ uint64_t split3_20(uint32_t a) {
    uint64_t x = a & 0x1fffffu;
    x = (x | (x << 32)) & 0x1f00000000ffffULL;
    x = (x | (x << 16)) & 0x1f0000ff0000ffULL;
    x = (x | (x << 8))  & 0x100f00f00f00f00fULL;
    x = (x | (x << 4))  & 0x10c30c30c30c30c3ULL;
    x = (x | (x << 2))  & 0x1249249249249249ULL;
    return x;
}

__global__ void hilbert_curve_3d_kernel(
    const float* __restrict__ points,
    const float* __restrict__ aabb_min,
    const float* __restrict__ aabb_max,
    int64_t* __restrict__ hilbert_keys,
    int32_t N, int32_t bits) {
    int32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float scale = static_cast<float>(1u << bits);
    uint32_t max_c = (1u << bits) - 1u;
    uint32_t X[3];
    for (int d = 0; d < 3; ++d) {
        float mn = aabb_min[d];
        float mx = aabb_max[d];
        float u = (points[static_cast<int64_t>(idx) * 3 + d] - mn) / (mx - mn);
        if (u < 0.0f) u = 0.0f;
        if (u > 1.0f) u = 1.0f;
        int32_t q = static_cast<int32_t>(floorf(u * scale));
        if (q < 0) q = 0;
        if (static_cast<uint32_t>(q) > max_c) q = static_cast<int32_t>(max_c);
        X[d] = static_cast<uint32_t>(q);
    }

    // Skilling (2004) 3D AxestoTranspose Gray-code Hilbert transformation
    uint32_t M = 1u << (bits - 1);
    for (uint32_t Q = M; Q > 1u; Q >>= 1) {
        uint32_t P = Q - 1u;
        for (int i = 0; i < 3; ++i) {
            if (X[i] & Q) {
                X[0] ^= P;
            } else {
                uint32_t t = (X[0] ^ X[i]) & P;
                X[0] ^= t;
                X[i] ^= t;
            }
        }
    }
    for (int i = 1; i < 3; ++i) X[i] ^= X[i - 1];
    uint32_t t = 0u;
    for (uint32_t Q = M; Q > 1u; Q >>= 1) {
        if (X[2] & Q) t ^= (Q - 1u);
    }
    for (int i = 0; i < 3; ++i) X[i] ^= t;

    uint64_t key = (split3_20(X[0]) << 2) | (split3_20(X[1]) << 1) | split3_20(X[2]);
    hilbert_keys[idx] = static_cast<int64_t>(key);
}

extern "C" void launch_hilbert_3d(
    const float* points, const float* aabb_min, const float* aabb_max,
    int64_t* hilbert_keys, int32_t N, int32_t bits, cudaStream_t stream) {
    if (N <= 0) return;
    int32_t threads = 256;
    int32_t blocks = (N + threads - 1) / threads;
    hilbert_curve_3d_kernel<<<blocks, threads, 0, stream>>>(
        points, aabb_min, aabb_max, hilbert_keys, N, bits);
}
