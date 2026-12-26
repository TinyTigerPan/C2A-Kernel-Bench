#include <cuda_runtime.h>
#include <stdint.h>

__global__ void fdtd_update_H_kernel(
    const float* __restrict__ Ex, const float* __restrict__ Ey, const float* __restrict__ Ez,
    const float* __restrict__ Hx, const float* __restrict__ Hy, const float* __restrict__ Hz,
    const float* __restrict__ da_h, const float* __restrict__ db_h,
    float* __restrict__ Hx_new, float* __restrict__ Hy_new, float* __restrict__ Hz_new,
    int NZ, int NY, int NX) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int z = blockIdx.z;
    if (x >= NX || y >= NY || z >= NZ) return;

    int strideZ = NY * NX;
    int idx = z * strideZ + y * NX + x;
    int xp = (x + 1 < NX) ? (x + 1) : x;
    int yp = (y + 1 < NY) ? (y + 1) : y;
    int zp = (z + 1 < NZ) ? (z + 1) : z;

    float ex0 = Ex[idx], ey0 = Ey[idx], ez0 = Ez[idx];
    float ex_zp = Ex[zp * strideZ + y * NX + x];
    float ex_yp = Ex[z * strideZ + yp * NX + x];
    float ey_zp = Ey[zp * strideZ + y * NX + x];
    float ey_xp = Ey[z * strideZ + y * NX + xp];
    float ez_yp = Ez[z * strideZ + yp * NX + x];
    float ez_xp = Ez[z * strideZ + y * NX + xp];

    float curl_ex = (ez_yp - ez0) - (ey_zp - ey0);
    float curl_ey = (ex_zp - ex0) - (ez_xp - ez0);
    float curl_ez = (ey_xp - ey0) - (ex_yp - ex0);

    float da = da_h[idx];
    float db = db_h[idx];
    Hx_new[idx] = fmaf(-db, curl_ex, da * Hx[idx]);
    Hy_new[idx] = fmaf(-db, curl_ey, da * Hy[idx]);
    Hz_new[idx] = fmaf(-db, curl_ez, da * Hz[idx]);
}

__global__ void fdtd_update_E_kernel(
    const float* __restrict__ Ex, const float* __restrict__ Ey, const float* __restrict__ Ez,
    const float* __restrict__ Hx, const float* __restrict__ Hy, const float* __restrict__ Hz,
    const float* __restrict__ ca_e, const float* __restrict__ cb_e,
    float* __restrict__ Ex_new, float* __restrict__ Ey_new, float* __restrict__ Ez_new,
    int NZ, int NY, int NX) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int z = blockIdx.z;
    if (x >= NX || y >= NY || z >= NZ) return;

    int strideZ = NY * NX;
    int idx = z * strideZ + y * NX + x;
    int xm = (x > 0) ? (x - 1) : 0;
    int ym = (y > 0) ? (y - 1) : 0;
    int zm = (z > 0) ? (z - 1) : 0;

    float hx0 = Hx[idx], hy0 = Hy[idx], hz0 = Hz[idx];
    float hx_zm = Hx[zm * strideZ + y * NX + x];
    float hx_ym = Hx[z * strideZ + ym * NX + x];
    float hy_zm = Hy[zm * strideZ + y * NX + x];
    float hy_xm = Hy[z * strideZ + y * NX + xm];
    float hz_ym = Hz[z * strideZ + ym * NX + x];
    float hz_xm = Hz[z * strideZ + y * NX + xm];

    float curl_hx = (hz0 - hz_ym) - (hy0 - hy_zm);
    float curl_hy = (hx0 - hx_zm) - (hz0 - hz_xm);
    float curl_hz = (hy0 - hy_xm) - (hx0 - hx_ym);

    float ca = ca_e[idx];
    float cb = cb_e[idx];
    Ex_new[idx] = fmaf(cb, curl_hx, ca * Ex[idx]);
    Ey_new[idx] = fmaf(cb, curl_hy, ca * Ey[idx]);
    Ez_new[idx] = fmaf(cb, curl_hz, ca * Ez[idx]);
}

extern "C" void launch_fdtd_3d_maxwell_pml(
    const float* Ex, const float* Ey, const float* Ez,
    const float* Hx, const float* Hy, const float* Hz,
    const float* ca_e, const float* cb_e, const float* da_h, const float* db_h,
    float* Ex_new, float* Ey_new, float* Ez_new,
    float* Hx_new, float* Hy_new, float* Hz_new,
    int NZ, int NY, int NX, cudaStream_t stream) {
    dim3 block(32, 8, 1);
    dim3 grid((NX + 31) / 32, (NY + 7) / 8, NZ);
    fdtd_update_H_kernel<<<grid, block, 0, stream>>>(
        Ex, Ey, Ez, Hx, Hy, Hz, da_h, db_h, Hx_new, Hy_new, Hz_new, NZ, NY, NX);
    fdtd_update_E_kernel<<<grid, block, 0, stream>>>(
        Ex, Ey, Ez, Hx_new, Hy_new, Hz_new, ca_e, cb_e, Ex_new, Ey_new, Ez_new, NZ, NY, NX);
}
