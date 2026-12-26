#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

// Neighbor-List Lennard-Jones 12-6 + Shifted-Force Reaction-Field Electrostatics
// Matches OpenMM (openmm/openmm platforms/cuda/src/kernels/nonbonded.cu)
__global__ void lj_coulomb_force_kernel(
    const float* __restrict__ pos,      // [N, 3]
    const float* __restrict__ charges,  // [N]
    const float* __restrict__ sigma,    // [N]
    const float* __restrict__ epsilon,  // [N]
    const int32_t* __restrict__ nbr_idx,// [N, MaxNbr], -1 padded
    float* __restrict__ forces,         // [N, 3]
    float* __restrict__ energy,         // [N]
    int64_t N, int32_t max_nbr,
    float box_x, float box_y, float box_z,
    float rcut, float k_rf, float c_rf, float coulomb_const
) {
    int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= N) return;

    float xi = pos[i * 3 + 0];
    float yi = pos[i * 3 + 1];
    float zi = pos[i * 3 + 2];
    float qi = charges[i];
    float si = sigma[i];
    float ei = epsilon[i];

    float inv_bx = 1.0f / box_x;
    float inv_by = 1.0f / box_y;
    float inv_bz = 1.0f / box_z;
    float rcut2 = rcut * rcut;

    float fx = 0.0f, fy = 0.0f, fz = 0.0f, en = 0.0f;
    const int32_t* row = nbr_idx + i * max_nbr;

    for (int32_t m = 0; m < max_nbr; ++m) {
        int32_t j = row[m];
        if (j < 0) continue;

        float dx = xi - pos[j * 3 + 0];
        float dy = yi - pos[j * 3 + 1];
        float dz = zi - pos[j * 3 + 2];

        dx -= box_x * rintf(dx * inv_bx);
        dy -= box_y * rintf(dy * inv_by);
        dz -= box_z * rintf(dz * inv_bz);

        float r2 = dx * dx + dy * dy + dz * dz;
        if (r2 < rcut2 && r2 > 1e-12f) {
            float inv_r = rsqrtf(r2);
            float inv_r2 = inv_r * inv_r;

            float sig_ij = 0.5f * (si + sigma[j]);
            float eps_ij = sqrtf(ei * epsilon[j]);
            float sr2 = (sig_ij * sig_ij) * inv_r2;
            float sr6 = sr2 * sr2 * sr2;
            float sr12 = sr6 * sr6;

            float u_lj = 4.0f * eps_ij * (sr12 - sr6);
            float f_lj = 24.0f * eps_ij * (2.0f * sr12 - sr6) * inv_r2;

            float qq = coulomb_const * qi * charges[j];
            float u_coul = qq * (inv_r + k_rf * r2 - c_rf);
            float f_coul = qq * (inv_r * inv_r2 - 2.0f * k_rf);

            float f_tot = f_lj + f_coul;
            fx += f_tot * dx;
            fy += f_tot * dy;
            fz += f_tot * dz;
            en += 0.5f * (u_lj + u_coul);
        }
    }

    forces[i * 3 + 0] = fx;
    forces[i * 3 + 1] = fy;
    forces[i * 3 + 2] = fz;
    energy[i] = en;
}
