#include <cuda_runtime.h>
#include <torch/extension.h>
#include <cstdint>

constexpr int P_TERMS = 16;

__global__ void fmm_m2l_kernel(
    const float* __restrict__ M_re,          // [N_src, 16]
    const float* __restrict__ M_im,          // [N_src, 16]
    const int32_t* __restrict__ interact_src,// [N_tgt, K]
    const int32_t* __restrict__ interact_type,// [N_tgt, K]
    const float* __restrict__ T_re,          // [T_ops, 16, 16]
    const float* __restrict__ T_im,          // [T_ops, 16, 16]
    float* __restrict__ L_re,                // [N_tgt, 16]
    float* __restrict__ L_im,                // [N_tgt, 16]
    int64_t N_tgt, int32_t K) {

    // 16 threads per target box (one thread per output harmonic u in 0..15)
    int64_t tid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t tgt = tid / P_TERMS;
    int32_t u = (int32_t)(tid % P_TERMS);
    if (tgt >= N_tgt) return;

    float acc_re = 0.0f;
    float acc_im = 0.0f;
    const int32_t* srcs = interact_src + tgt * K;
    const int32_t* typs = interact_type + tgt * K;

    for (int k = 0; k < K; ++k) {
        int32_t s = srcs[k];
        if (s < 0) continue;
        int32_t t = typs[k];
        const float* tre_row = T_re + (t * P_TERMS + u) * P_TERMS;
        const float* tim_row = T_im + (t * P_TERMS + u) * P_TERMS;
        const float* mre = M_re + s * P_TERMS;
        const float* mim = M_im + s * P_TERMS;
        #pragma unroll
        for (int v = 0; v < P_TERMS; ++v) {
            float tr = tre_row[v], ti = tim_row[v];
            float mr = mre[v], mi = mim[v];
            acc_re += tr * mr - ti * mi;
            acc_im += tr * mi + ti * mr;
        }
    }
    L_re[tgt * P_TERMS + u] = acc_re;
    L_im[tgt * P_TERMS + u] = acc_im;
}

std::vector<torch::Tensor> fmm_m2l_translation_cuda(
    torch::Tensor M_re, torch::Tensor M_im,
    torch::Tensor interact_src, torch::Tensor interact_type,
    torch::Tensor T_re, torch::Tensor T_im) {
    int64_t N_tgt = interact_src.size(0);
    int32_t K = (int32_t)interact_src.size(1);
    auto L_re = torch::empty({N_tgt, P_TERMS}, M_re.options().dtype(torch::kFloat32));
    auto L_im = torch::empty({N_tgt, P_TERMS}, M_re.options().dtype(torch::kFloat32));
    if (N_tgt == 0) return {L_re, L_im};
    int threads = 256;
    int blocks = (int)((N_tgt * P_TERMS + threads - 1) / threads);
    fmm_m2l_kernel<<<blocks, threads>>>(
        M_re.data_ptr<float>(), M_im.data_ptr<float>(),
        interact_src.data_ptr<int32_t>(), interact_type.data_ptr<int32_t>(),
        T_re.data_ptr<float>(), T_im.data_ptr<float>(),
        L_re.data_ptr<float>(), L_im.data_ptr<float>(),
        N_tgt, K);
    return {L_re, L_im};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("fmm_m2l_translation", &fmm_m2l_translation_cuda, "FMM Complex M2L Translation CUDA");
}
