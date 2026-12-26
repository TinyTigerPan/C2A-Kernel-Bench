#include <cuda_runtime.h>
#include <stdint.h>
#include <math.h>

constexpr float BIG_VAL = 1e30f;

__global__ void eikonal_redblack_half_kernel(
    float* __restrict__ T,
    const float* __restrict__ slowness,
    int NZ, int NY, int NX, int color
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int z = blockIdx.z;
    if (x >= NX || y >= NY || z >= NZ) return;
    if (((x + y + z) & 1) != color) return;

    size_t idx = ((size_t)z * NY + y) * NX + x;
    float t_old = T[idx];
    float h = slowness[idx];

    float tx = BIG_VAL;
    if (x > 0)      tx = fminf(tx, T[idx - 1]);
    if (x + 1 < NX) tx = fminf(tx, T[idx + 1]);

    float ty = BIG_VAL;
    if (y > 0)      ty = fminf(ty, T[idx - NX]);
    if (y + 1 < NY) ty = fminf(ty, T[idx + NX]);

    float tz = BIG_VAL;
    size_t plane = (size_t)NY * NX;
    if (z > 0)      tz = fminf(tz, T[idx - plane]);
    if (z + 1 < NZ) tz = fminf(tz, T[idx + plane]);

    float a = tx, b = ty, c = tz;
    if (a > b) { float tmp = a; a = b; b = tmp; }
    if (b > c) { float tmp = b; b = c; c = tmp; }
    if (a > b) { float tmp = a; a = b; b = tmp; }

    float t_cand = a + h;
    if (t_cand > b) {
        float dab = a - b;
        float disc2 = 2.0f * h * h - dab * dab;
        if (disc2 < 0.0f) disc2 = 0.0f;
        t_cand = 0.5f * (a + b + sqrtf(disc2));
        if (t_cand > c) {
            float dbc = b - c;
            float dac = a - c;
            float disc3 = 3.0f * h * h - (dab * dab + dbc * dbc + dac * dac);
            if (disc3 < 0.0f) disc3 = 0.0f;
            t_cand = (a + b + c + sqrtf(disc3)) * (1.0f / 3.0f);
        }
    }
    T[idx] = fminf(t_old, t_cand);
}

extern "C" void launch_eikonal_redblack_3d(
    float* T, const float* slowness, int NZ, int NY, int NX, int n_iters, void* stream
) {
    dim3 block(32, 8, 1);
    dim3 grid((NX + 31) / 32, (NY + 7) / 8, NZ);
    for (int it = 0; it < n_iters; ++it) {
        eikonal_redblack_half_kernel<<<grid, block, 0, (cudaStream_t)stream>>>(T, slowness, NZ, NY, NX, 0);
        eikonal_redblack_half_kernel<<<grid, block, 0, (cudaStream_t)stream>>>(T, slowness, NZ, NY, NX, 1);
    }
}
