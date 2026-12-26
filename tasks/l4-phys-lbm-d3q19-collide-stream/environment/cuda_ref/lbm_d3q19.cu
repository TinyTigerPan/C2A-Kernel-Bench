#include <cuda_runtime.h>
#include <stdint.h>

// 3D Lattice Boltzmann Method (LBM D3Q19)
// Fused Pull-Streaming + Bounce-Back Solid Obstacles + Macroscopic Moments + 2nd-Order Equilibrium + BGK Collision
// Inspired by FluidX3D (ProjectPhysX/FluidX3D) & Sailfish (sailfish-team/sailfish)
__constant__ int8_t CX[19]  = {0, 1,-1, 0, 0, 0, 0, 1,-1, 1,-1, 1,-1, 1,-1, 0, 0, 0, 0};
__constant__ int8_t CY[19]  = {0, 0, 0, 1,-1, 0, 0, 1,-1,-1, 1, 0, 0, 0, 0, 1,-1, 1,-1};
__constant__ int8_t CZ[19]  = {0, 0, 0, 0, 0, 1,-1, 0, 0, 0, 0, 1,-1,-1, 1, 1,-1,-1, 1};
__constant__ int8_t OPP[19] = {0, 2, 1, 4, 3, 6, 5, 8, 7,10, 9,12,11,14,13,16,15,18,17};
__constant__ float  WQ[19]  = {
    1.0f/3.0f,
    1.0f/18.0f, 1.0f/18.0f, 1.0f/18.0f, 1.0f/18.0f, 1.0f/18.0f, 1.0f/18.0f,
    1.0f/36.0f, 1.0f/36.0f, 1.0f/36.0f, 1.0f/36.0f, 1.0f/36.0f, 1.0f/36.0f,
    1.0f/36.0f, 1.0f/36.0f, 1.0f/36.0f, 1.0f/36.0f, 1.0f/36.0f, 1.0f/36.0f
};

__global__ void lbm_d3q19_collide_stream_kernel(
    const float* __restrict__ f_in,   // [NZ, NY, NX, 19]
    const uint8_t* __restrict__ solid,// [NZ, NY, NX]
    float* __restrict__ f_out,        // [NZ, NY, NX, 19]
    float* __restrict__ rho_out,      // [NZ, NY, NX]
    float* __restrict__ vel_out,      // [NZ, NY, NX, 3]
    int32_t NZ, int32_t NY, int32_t NX, float omega
) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total = static_cast<int64_t>(NZ) * NY * NX;
    if (idx >= total) return;

    int32_t x = static_cast<int32_t>(idx % NX);
    int64_t tmp = idx / NX;
    int32_t y = static_cast<int32_t>(tmp % NY);
    int32_t z = static_cast<int32_t>(tmp / NY);

    if (solid[idx] != 0) {
        rho_out[idx] = 0.0f;
        vel_out[idx * 3 + 0] = 0.0f;
        vel_out[idx * 3 + 1] = 0.0f;
        vel_out[idx * 3 + 2] = 0.0f;
        const float* fi = f_in + idx * 19;
        float* fo = f_out + idx * 19;
        #pragma unroll
        for (int q = 0; q < 19; ++q) fo[q] = fi[q];
        return;
    }

    float fl[19];
    #pragma unroll
    for (int q = 0; q < 19; ++q) {
        int32_t sx = x - CX[q]; if (sx < 0) sx += NX; else if (sx >= NX) sx -= NX;
        int32_t sy = y - CY[q]; if (sy < 0) sy += NY; else if (sy >= NY) sy -= NY;
        int32_t sz = z - CZ[q]; if (sz < 0) sz += NZ; else if (sz >= NZ) sz -= NZ;
        int64_t sidx = (static_cast<int64_t>(sz) * NY + sy) * NX + sx;
        if (solid[sidx] != 0) {
            fl[q] = f_in[idx * 19 + OPP[q]];
        } else {
            fl[q] = f_in[sidx * 19 + q];
        }
    }

    float rho = 0.0f, mx = 0.0f, my = 0.0f, mz = 0.0f;
    #pragma unroll
    for (int q = 0; q < 19; ++q) {
        rho += fl[q];
        mx += static_cast<float>(CX[q]) * fl[q];
        my += static_cast<float>(CY[q]) * fl[q];
        mz += static_cast<float>(CZ[q]) * fl[q];
    }
    float inv_rho = 1.0f / rho;
    float ux = mx * inv_rho, uy = my * inv_rho, uz = mz * inv_rho;
    float u2 = ux * ux + uy * uy + uz * uz;

    rho_out[idx] = rho;
    vel_out[idx * 3 + 0] = ux;
    vel_out[idx * 3 + 1] = uy;
    vel_out[idx * 3 + 2] = uz;

    float* fo = f_out + idx * 19;
    float one_minus_om = 1.0f - omega;
    #pragma unroll
    for (int q = 0; q < 19; ++q) {
        float eu = static_cast<float>(CX[q]) * ux + static_cast<float>(CY[q]) * uy + static_cast<float>(CZ[q]) * uz;
        float feq = WQ[q] * rho * (1.0f + 3.0f * eu + 4.5f * eu * eu - 1.5f * u2);
        fo[q] = one_minus_om * fl[q] + omega * feq;
    }
}
