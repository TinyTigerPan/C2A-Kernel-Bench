#include <cuda_runtime.h>
#include <cstdint>
#include <cmath>

__global__ void nerfacc_octree_raymarch_kernel(
    const float* __restrict__ rays_o,
    const float* __restrict__ rays_d,
    const float* __restrict__ t_min,
    const float* __restrict__ t_max,
    const uint8_t* __restrict__ occ_bitfield,
    const float* __restrict__ aabb,
    float step_size,
    int max_steps,
    int R,
    int G,
    float* __restrict__ t_starts,
    float* __restrict__ t_ends,
    int* __restrict__ n_samples)
{
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= R) return;

    float ox = rays_o[r * 3 + 0];
    float oy = rays_o[r * 3 + 1];
    float oz = rays_o[r * 3 + 2];
    float dx = rays_d[r * 3 + 0];
    float dy = rays_d[r * 3 + 1];
    float dz = rays_d[r * 3 + 2];

    float xmin = aabb[0], ymin = aabb[1], zmin = aabb[2];
    float xmax = aabb[3], ymax = aabb[4], zmax = aabb[5];

    float inv_dx = (fabsf(dx) > 1e-8f) ? (1.0f / dx) : (dx >= 0.0f ? 1e8f : -1e8f);
    float inv_dy = (fabsf(dy) > 1e-8f) ? (1.0f / dy) : (dy >= 0.0f ? 1e8f : -1e8f);
    float inv_dz = (fabsf(dz) > 1e-8f) ? (1.0f / dz) : (dz >= 0.0f ? 1e8f : -1e8f);

    float tx0 = (xmin - ox) * inv_dx;
    float tx1 = (xmax - ox) * inv_dx;
    float ty0 = (ymin - oy) * inv_dy;
    float ty1 = (ymax - oy) * inv_dy;
    float tz0 = (zmin - oz) * inv_dz;
    float tz1 = (zmax - oz) * inv_dz;

    float t_enter = fmaxf(t_min[r], fmaxf(fminf(tx0, tx1), fmaxf(fminf(ty0, ty1), fminf(tz0, tz1))));
    float t_exit  = fminf(t_max[r], fminf(fmaxf(tx0, tx1), fminf(fmaxf(ty0, ty1), fmaxf(tz0, tz1))));

    int base = r * max_steps;
    int cnt = 0;

    if (t_enter < t_exit && step_size > 0.0f && max_steps > 0) {
        float vx = (xmax - xmin) / (float)G;
        float vy = (ymax - ymin) / (float)G;
        float vz = (zmax - zmin) / (float)G;
        float inv_vx = (float)G / (xmax - xmin);
        float inv_vy = (float)G / (ymax - ymin);
        float inv_vz = (float)G / (zmax - zmin);

        int k = 0;
        while (cnt < max_steps) {
            float t0 = t_enter + (float)k * step_size;
            if (t0 >= t_exit) break;
            float t1 = fminf(t0 + step_size, t_exit);
            float tm = 0.5f * (t0 + t1);

            float px = ox + tm * dx;
            float py = oy + tm * dy;
            float pz = oz + tm * dz;

            int ix = (int)floorf((px - xmin) * inv_vx);
            int iy = (int)floorf((py - ymin) * inv_vy);
            int iz = (int)floorf((pz - zmin) * inv_vz);
            ix = ix < 0 ? 0 : (ix >= G ? G - 1 : ix);
            iy = iy < 0 ? 0 : (iy >= G ? G - 1 : iy);
            iz = iz < 0 ? 0 : (iz >= G ? G - 1 : iz);

            int vid = (ix * G + iy) * G + iz;
            uint8_t occ = (occ_bitfield[vid >> 3] >> (vid & 7)) & 1u;

            if (occ) {
                t_starts[base + cnt] = t0;
                t_ends[base + cnt] = t1;
                cnt++;
                k++;
            } else {
                // DDA empty-space jump to next voxel boundary
                float bx = xmin + (float)(dx >= 0.0f ? (ix + 1) : ix) * vx;
                float by = ymin + (float)(dy >= 0.0f ? (iy + 1) : iy) * vy;
                float bz = zmin + (float)(dz >= 0.0f ? (iz + 1) : iz) * vz;
                float txn = (fabsf(dx) > 1e-8f) ? (bx - ox) * inv_dx : 1e30f;
                float tyn = (fabsf(dy) > 1e-8f) ? (by - oy) * inv_dy : 1e30f;
                float tzn = (fabsf(dz) > 1e-8f) ? (bz - oz) * inv_dz : 1e30f;
                float t_cell_exit = fminf(txn, fminf(tyn, tzn));
                int k_next = (int)floorf((t_cell_exit - t_enter - 1e-4f) / step_size - 0.5f);
                k = (k_next > k) ? k_next : (k + 1);
            }
        }
    }

    for (int i = cnt; i < max_steps; ++i) {
        t_starts[base + i] = 0.0f;
        t_ends[base + i] = 0.0f;
    }
    n_samples[r] = cnt;
}

extern "C" void launch_nerfacc_octree_raymarch(
    const float* rays_o, const float* rays_d,
    const float* t_min, const float* t_max,
    const uint8_t* occ_bitfield, const float* aabb,
    float step_size, int max_steps, int R, int G,
    float* t_starts, float* t_ends, int* n_samples,
    void* stream)
{
    int threads = 256;
    int blocks = (R + threads - 1) / threads;
    nerfacc_octree_raymarch_kernel<<<blocks, threads, 0, (cudaStream_t)stream>>>(
        rays_o, rays_d, t_min, t_max, occ_bitfield, aabb,
        step_size, max_steps, R, G, t_starts, t_ends, n_samples);
}
