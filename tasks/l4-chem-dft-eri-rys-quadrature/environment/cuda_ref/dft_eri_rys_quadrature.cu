#include <cuda_runtime.h>
#include <torch/extension.h>
#include <cstdint>
#include <cmath>

// 6-point Gauss-Legendre quadrature on [0, 1] for Boys function F_m(T) = int_0^1 t^{2m} exp(-T t^2) dt
__device__ __constant__ float GL6_X2[6] = {
    0.00114009162798957f,
    0.02869476995464123f,
    0.14492518595015338f,
    0.38354437203335034f,
    0.68990415642090575f,
    0.93360960583114161f
};
__device__ __constant__ float GL6_W[6] = {
    0.08566224618958518f,
    0.18038078652406936f,
    0.23395696728634555f,
    0.23395696728634555f,
    0.18038078652406936f,
    0.08566224618958518f
};
constexpr float TWO_PI_5_2 = 34.986836655249726f; // 2 * pi^(5/2)

__global__ void dft_eri_psps_kernel(
    const float* __restrict__ sh_centers, // [N_sh, 3]
    const float* __restrict__ sh_alpha,   // [N_sh]
    const float* __restrict__ sh_coeff,   // [N_sh]
    const int32_t* __restrict__ quartets, // [Q, 4]
    float* __restrict__ out,              // [Q, 3, 3]
    int64_t Q) {

    int64_t qid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (qid >= Q) return;

    int32_t si = quartets[qid * 4 + 0];
    int32_t sj = quartets[qid * 4 + 1];
    int32_t sk = quartets[qid * 4 + 2];
    int32_t sl = quartets[qid * 4 + 3];

    float ax = sh_centers[si * 3 + 0], ay = sh_centers[si * 3 + 1], az = sh_centers[si * 3 + 2];
    float bx = sh_centers[sj * 3 + 0], by = sh_centers[sj * 3 + 1], bz = sh_centers[sj * 3 + 2];
    float cx = sh_centers[sk * 3 + 0], cy = sh_centers[sk * 3 + 1], cz = sh_centers[sk * 3 + 2];
    float dx = sh_centers[sl * 3 + 0], dy = sh_centers[sl * 3 + 1], dz = sh_centers[sl * 3 + 2];

    float alpha = sh_alpha[si], beta = sh_alpha[sj], gamma = sh_alpha[sk], delta = sh_alpha[sl];
    float ci = sh_coeff[si], cj = sh_coeff[sj], ck = sh_coeff[sk], cl = sh_coeff[sl];

    float p = alpha + beta;
    float inv_p = 1.0f / p;
    float mu_ab = alpha * beta * inv_p;
    float abx = ax - bx, aby = ay - by, abz = az - bz;
    float rab2 = abx * abx + aby * aby + abz * abz;
    float px = (alpha * ax + beta * bx) * inv_p;
    float py = (alpha * ay + beta * by) * inv_p;
    float pz = (alpha * az + beta * bz) * inv_p;

    float q = gamma + delta;
    float inv_q = 1.0f / q;
    float mu_cd = gamma * delta * inv_q;
    float cdx = cx - dx, cdy = cy - dy, cdz = cz - dz;
    float rcd2 = cdx * cdx + cdy * cdy + cdz * cdz;
    float qx = (gamma * cx + delta * dx) * inv_q;
    float qy = (gamma * cy + delta * dy) * inv_q;
    float qz = (gamma * cz + delta * dz) * inv_q;

    float pq_sum = p + q;
    float inv_pq_sum = 1.0f / pq_sum;
    float rho = p * q * inv_pq_sum;

    float pqx = px - qx, pqy = py - qy, pqz = pz - qz;
    float rpq2 = pqx * pqx + pqy * pqy + pqz * pqz;
    float T = rho * rpq2;

    float pref = ci * cj * ck * cl * TWO_PI_5_2 * inv_p * inv_q * rsqrtf(pq_sum) * expf(-(mu_ab * rab2 + mu_cd * rcd2));

    float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f;
    #pragma unroll
    for (int g = 0; g < 6; ++g) {
        float x2 = GL6_X2[g];
        float w = GL6_W[g] * expf(-T * x2);
        f0 += w;
        float wx2 = w * x2;
        f1 += wx2;
        f2 += wx2 * x2;
    }
    f0 *= pref;
    f1 *= pref;
    f2 *= pref;

    float pa[3] = {px - ax, py - ay, pz - az};
    float qc[3] = {qx - cx, qy - cy, qz - cz};
    float wp_scale = -q * inv_pq_sum;
    float wq_scale =  p * inv_pq_sum;
    float wp[3] = {wp_scale * pqx, wp_scale * pqy, wp_scale * pqz};
    float wq[3] = {wq_scale * pqx, wq_scale * pqy, wq_scale * pqz};
    float half_inv_pq = 0.5f * inv_pq_sum * f1;

    float* dst = out + qid * 9;
    #pragma unroll
    for (int a = 0; a < 3; ++a) {
        float psss0 = pa[a] * f0 + wp[a] * f1;
        float psss1 = pa[a] * f1 + wp[a] * f2;
        #pragma unroll
        for (int c = 0; c < 3; ++c) {
            float val = qc[c] * psss0 + wq[c] * psss1;
            if (a == c) val += half_inv_pq;
            dst[a * 3 + c] = val;
        }
    }
}

torch::Tensor dft_eri_rys_quadrature_cuda(
    torch::Tensor sh_centers, torch::Tensor sh_alpha,
    torch::Tensor sh_coeff, torch::Tensor quartets) {
    int64_t Q = quartets.size(0);
    auto out = torch::empty({Q, 3, 3}, sh_centers.options().dtype(torch::kFloat32));
    if (Q == 0) return out;
    int threads = 256;
    int blocks = (int)((Q + threads - 1) / threads);
    dft_eri_psps_kernel<<<blocks, threads>>>(
        sh_centers.data_ptr<float>(), sh_alpha.data_ptr<float>(),
        sh_coeff.data_ptr<float>(), quartets.data_ptr<int32_t>(),
        out.data_ptr<float>(), Q);
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("dft_eri_rys_quadrature", &dft_eri_rys_quadrature_cuda, "DFT ERI (ps|ps) Rys/Boys Quadrature CUDA");
}
