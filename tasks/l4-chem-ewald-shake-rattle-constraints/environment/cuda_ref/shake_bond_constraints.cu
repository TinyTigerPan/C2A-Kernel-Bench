#include <cuda_runtime.h>
#include <torch/extension.h>
#include <cstdint>

__global__ void shake_constraints_kernel(
    const float* __restrict__ pos_old,          // [B, 4, 3]
    const float* __restrict__ pos_unconstrained,// [B, 4, 3]
    const float* __restrict__ inv_mass,         // [B, 4]
    const int32_t* __restrict__ bond_pairs,     // [M, 2]
    const float* __restrict__ bond_len_sq,      // [B, M]
    float* __restrict__ pos_out,                // [B, 4, 3]
    int64_t B, int32_t M, int32_t n_iters) {

    int64_t b = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B) return;

    float rx[4], ry[4], rz[4];
    float ox[4], oy[4], oz[4];
    float im[4];

    const float* po = pos_old + b * 12;
    const float* pu = pos_unconstrained + b * 12;
    const float* pm = inv_mass + b * 4;
    #pragma unroll
    for (int a = 0; a < 4; ++a) {
        ox[a] = po[a * 3 + 0]; oy[a] = po[a * 3 + 1]; oz[a] = po[a * 3 + 2];
        rx[a] = pu[a * 3 + 0]; ry[a] = pu[a * 3 + 1]; rz[a] = pu[a * 3 + 2];
        im[a] = pm[a];
    }

    int32_t ba[6], bb[6];
    float rox[6], roy[6], roz[6], d2[6], inv_2im[6];
    const float* bd = bond_len_sq + b * M;
    for (int k = 0; k < M; ++k) {
        int a1 = bond_pairs[k * 2 + 0];
        int a2 = bond_pairs[k * 2 + 1];
        ba[k] = a1; bb[k] = a2;
        rox[k] = ox[a1] - ox[a2];
        roy[k] = oy[a1] - oy[a2];
        roz[k] = oz[a1] - oz[a2];
        d2[k] = bd[k];
        inv_2im[k] = 2.0f * (im[a1] + im[a2]);
    }

    for (int it = 0; it < n_iters; ++it) {
        for (int k = 0; k < M; ++k) {
            int a1 = ba[k], a2 = bb[k];
            float dx = rx[a1] - rx[a2];
            float dy = ry[a1] - ry[a2];
            float dz = rz[a1] - rz[a2];
            float diff = d2[k] - (dx * dx + dy * dy + dz * dz);
            float dot = dx * rox[k] + dy * roy[k] + dz * roz[k];
            dot = fmaxf(dot, 1e-6f);
            float lam = diff / (inv_2im[k] * dot);
            float s1 = lam * im[a1];
            float s2 = lam * im[a2];
            rx[a1] += s1 * rox[k]; ry[a1] += s1 * roy[k]; rz[a1] += s1 * roz[k];
            rx[a2] -= s2 * rox[k]; ry[a2] -= s2 * roy[k]; rz[a2] -= s2 * roz[k];
        }
    }

    float* outp = pos_out + b * 12;
    #pragma unroll
    for (int a = 0; a < 4; ++a) {
        outp[a * 3 + 0] = rx[a];
        outp[a * 3 + 1] = ry[a];
        outp[a * 3 + 2] = rz[a];
    }
}

torch::Tensor shake_bond_constraints_cuda(
    torch::Tensor pos_old, torch::Tensor pos_unconstrained,
    torch::Tensor inv_mass, torch::Tensor bond_pairs,
    torch::Tensor bond_len_sq, int64_t n_iters) {
    int64_t B = pos_old.size(0);
    int32_t M = (int32_t)bond_pairs.size(0);
    auto out = torch::empty({B, 4, 3}, pos_old.options().dtype(torch::kFloat32));
    if (B == 0) return out;
    int threads = 256;
    int blocks = (int)((B + threads - 1) / threads);
    shake_constraints_kernel<<<blocks, threads>>>(
        pos_old.data_ptr<float>(), pos_unconstrained.data_ptr<float>(),
        inv_mass.data_ptr<float>(), bond_pairs.data_ptr<int32_t>(),
        bond_len_sq.data_ptr<float>(), out.data_ptr<float>(),
        B, M, (int32_t)n_iters);
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("shake_bond_constraints", &shake_bond_constraints_cuda, "MD SHAKE Holonomic Bond Constraints CUDA");
}
