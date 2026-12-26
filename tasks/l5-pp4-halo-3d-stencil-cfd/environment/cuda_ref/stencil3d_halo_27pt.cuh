// Reference CUDA pattern: Multi-GPU Z-Slab Domain-Decomposed 3D 27-Point Periodic Stencil with Halo Exchange
// Inspired by NVIDIA/multi-gpu-programming-models (3D stencil halo exchange + interior/boundary overlap)
#pragma once
#include <cuda_runtime.h>
#include <stdint.h>

__global__ void stencil3d_27pt_cuda(
    const float* __restrict__ u_local,  // [NZ, NY, NX]
    const float* __restrict__ halo_lo,  // [NY, NX] (z = -1)
    const float* __restrict__ halo_hi,  // [NY, NX] (z = NZ)
    const float* __restrict__ weights,  // [27]
    float* __restrict__ u_next,         // [NZ, NY, NX]
    int64_t NZ, int64_t NY, int64_t NX, int64_t z_start, int64_t z_end) {
    int64_t x = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t y = (int64_t)blockIdx.y * blockDim.y + threadIdx.y;
    int64_t z = z_start + blockIdx.z;
    if (z >= z_end || y >= NY || x >= NX) return;
    float acc = 0.0f;
    for (int dz = -1; dz <= 1; ++dz) {
        int64_t zz = z + dz;
        const float* plane = (zz < 0) ? halo_lo : ((zz >= NZ) ? halo_hi : (u_local + zz * NY * NX));
        for (int dy = -1; dy <= 1; ++dy) {
            int64_t yy = (y + dy + NY) % NY;
            for (int dx = -1; dx <= 1; ++dx) {
                int64_t xx = (x + dx + NX) % NX;
                float w = weights[(dz + 1) * 9 + (dy + 1) * 3 + (dx + 1)];
                acc += w * plane[yy * NX + xx];
            }
        }
    }
    u_next[(z * NY + y) * NX + x] = acc;
}
