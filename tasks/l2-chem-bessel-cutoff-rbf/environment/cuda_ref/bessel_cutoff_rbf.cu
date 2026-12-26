#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

// Fused Molecular Edge Distance + Spherical Bessel Radial Basis + Polynomial Envelope Cutoff
// Matches MACE (ACEsuit/mace mace/modules/radial.py) BesselBasis + PolynomialCutoff
__global__ void bessel_cutoff_rbf_kernel(
    const float* __restrict__ pos,        // [N_atoms, 3]
    const int32_t* __restrict__ edge_idx, // [2, E]
    float* __restrict__ rbf_out,          // [E, n_rbf]
    float* __restrict__ dist_out,         // [E]
    int64_t E,
    float r_cut,
    int32_t n_rbf,
    int32_t p
) {
    int64_t e = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (e >= E) return;

    int32_t src = edge_idx[e];
    int32_t dst = edge_idx[E + e];

    float dx = pos[dst * 3 + 0] - pos[src * 3 + 0];
    float dy = pos[dst * 3 + 1] - pos[src * 3 + 1];
    float dz = pos[dst * 3 + 2] - pos[src * 3 + 2];
    float r = sqrtf(dx * dx + dy * dy + dz * dz);
    dist_out[e] = r;

    float* out_row = rbf_out + e * n_rbf;
    if (r >= r_cut) {
        for (int32_t n = 0; n < n_rbf; ++n) out_row[n] = 0.0f;
        return;
    }

    float u = r / r_cut;
    float u_p = powf(u, static_cast<float>(p));
    float fp = static_cast<float>(p);
    float env = 1.0f
        - 0.5f * (fp + 1.0f) * (fp + 2.0f) * u_p
        + fp * (fp + 2.0f) * (u_p * u)
        - 0.5f * fp * (fp + 1.0f) * (u_p * u * u);

    float pref = sqrtf(2.0f / r_cut);
    constexpr float PI = 3.14159265358979323846f;
    float base_arg = PI * u;
    if (r > 1e-7f) {
        float scale = (pref * env) / r;
        for (int32_t n = 1; n <= n_rbf; ++n) {
            out_row[n - 1] = scale * sinf(static_cast<float>(n) * base_arg);
        }
    } else {
        float scale = pref * env * (PI / r_cut);
        for (int32_t n = 1; n <= n_rbf; ++n) {
            out_row[n - 1] = scale * static_cast<float>(n);
        }
    }
}
