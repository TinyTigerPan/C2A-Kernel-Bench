#include <cuda_runtime.h>
#include <torch/extension.h>
#include <cstdint>
#include <cmath>

constexpr float PI_F = 3.14159265358979323846f;

__global__ void sph_pass1_density_eos_kernel(
    const float* __restrict__ pos,      // [N, 3]
    const float* __restrict__ mass,     // [N]
    const int32_t* __restrict__ nbr_idx,// [N, K]
    float* __restrict__ rho_out,        // [N]
    float* __restrict__ p_over_rho2,    // [N]
    int64_t N, int32_t K, float h, float rho0, float c0, float gamma_eos) {

    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;

    float inv_h = 1.0f / h;
    float alpha_d = 21.0f / (16.0f * PI_F * h * h * h);
    float xi = pos[i * 3 + 0], yi = pos[i * 3 + 1], zi = pos[i * 3 + 2];
    float rho = mass[i] * alpha_d; // self-contribution q=0 -> W(0) = alpha_d

    const int32_t* nbrs = nbr_idx + i * K;
    for (int k = 0; k < K; ++k) {
        int32_t j = nbrs[k];
        if (j < 0 || j == i) continue;
        float dx = xi - pos[j * 3 + 0];
        float dy = yi - pos[j * 3 + 1];
        float dz = zi - pos[j * 3 + 2];
        float r = sqrtf(dx * dx + dy * dy + dz * dz);
        float q = r * inv_h;
        if (q < 2.0f) {
            float t = 1.0f - 0.5f * q;
            float t2 = t * t;
            float w = alpha_d * (t2 * t2) * (2.0f * q + 1.0f);
            rho += mass[j] * w;
        }
    }
    rho_out[i] = rho;
    float ratio = fmaxf(rho / rho0, 1e-6f);
    float B_eos = (rho0 * c0 * c0) / gamma_eos;
    float P = B_eos * (expf(gamma_eos * logf(ratio)) - 1.0f);
    p_over_rho2[i] = P / (rho * rho);
}

__global__ void sph_pass2_accel_kernel(
    const float* __restrict__ pos,        // [N, 3]
    const float* __restrict__ vel,        // [N, 3]
    const float* __restrict__ mass,       // [N]
    const int32_t* __restrict__ nbr_idx,  // [N, K]
    const float* __restrict__ rho,        // [N]
    const float* __restrict__ p_over_rho2,// [N]
    float* __restrict__ accel_out,        // [N, 3]
    int64_t N, int32_t K, float h, float c0, float alpha_visc) {

    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;

    float inv_h = 1.0f / h;
    float alpha_d = 21.0f / (16.0f * PI_F * h * h * h);
    float grad_coeff = -5.0f * alpha_d * inv_h * inv_h;
    float eps_r2 = 0.01f * h * h;

    float xi = pos[i * 3 + 0], yi = pos[i * 3 + 1], zi = pos[i * 3 + 2];
    float vxi = vel[i * 3 + 0], vyi = vel[i * 3 + 1], vzi = vel[i * 3 + 2];
    float rho_i = rho[i];
    float pr2_i = p_over_rho2[i];

    float ax = 0.0f, ay = 0.0f, az = 0.0f;
    const int32_t* nbrs = nbr_idx + i * K;
    for (int k = 0; k < K; ++k) {
        int32_t j = nbrs[k];
        if (j < 0 || j == i) continue;
        float dx = xi - pos[j * 3 + 0];
        float dy = yi - pos[j * 3 + 1];
        float dz = zi - pos[j * 3 + 2];
        float r2 = dx * dx + dy * dy + dz * dz;
        float r = sqrtf(r2);
        float q = r * inv_h;
        if (q < 2.0f) {
            float t = 1.0f - 0.5f * q;
            float gfac = grad_coeff * t * t * t;
            float dvx = vxi - vel[j * 3 + 0];
            float dvy = vyi - vel[j * 3 + 1];
            float dvz = vzi - vel[j * 3 + 2];
            float vdotr = dvx * dx + dvy * dy + dvz * dz;
            float pi_ij = 0.0f;
            if (vdotr < 0.0f) {
                float mu_ij = (h * vdotr) / (r2 + eps_r2);
                float rho_bar = 0.5f * (rho_i + rho[j]);
                pi_ij = (-alpha_visc * c0 * mu_ij) / rho_bar;
            }
            float f = -mass[j] * (pr2_i + p_over_rho2[j] + pi_ij) * gfac;
            ax += f * dx;
            ay += f * dy;
            az += f * dz;
        }
    }
    accel_out[i * 3 + 0] = ax;
    accel_out[i * 3 + 1] = ay;
    accel_out[i * 3 + 2] = az;
}

std::vector<torch::Tensor> sph_fluid_wendland_c2_cuda(
    torch::Tensor pos, torch::Tensor vel, torch::Tensor mass, torch::Tensor nbr_idx,
    double h, double rho0, double c0, double gamma_eos, double alpha_visc) {
    int64_t N = pos.size(0);
    int32_t K = (int32_t)nbr_idx.size(1);
    auto rho = torch::empty({N}, pos.options().dtype(torch::kFloat32));
    auto accel = torch::empty({N, 3}, pos.options().dtype(torch::kFloat32));
    if (N == 0) return {rho, accel};
    auto pr2 = torch::empty({N}, pos.options().dtype(torch::kFloat32));
    int threads = 256;
    int blocks = (int)((N + threads - 1) / threads);
    sph_pass1_density_eos_kernel<<<blocks, threads>>>(
        pos.data_ptr<float>(), mass.data_ptr<float>(), nbr_idx.data_ptr<int32_t>(),
        rho.data_ptr<float>(), pr2.data_ptr<float>(),
        N, K, (float)h, (float)rho0, (float)c0, (float)gamma_eos);
    sph_pass2_accel_kernel<<<blocks, threads>>>(
        pos.data_ptr<float>(), vel.data_ptr<float>(), mass.data_ptr<float>(),
        nbr_idx.data_ptr<int32_t>(), rho.data_ptr<float>(), pr2.data_ptr<float>(),
        accel.data_ptr<float>(), N, K, (float)h, (float)c0, (float)alpha_visc);
    return {rho, accel};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("sph_fluid_wendland_c2", &sph_fluid_wendland_c2_cuda, "SPH 3D Wendland-C2 Density + EOS + Momentum CUDA");
}
