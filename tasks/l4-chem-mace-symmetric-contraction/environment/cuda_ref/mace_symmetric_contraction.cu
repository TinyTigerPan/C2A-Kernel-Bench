#include <cuda_runtime.h>
#include <torch/extension.h>
#include <cstdint>

__global__ void mace_sym_contract_kernel(
    const float* __restrict__ node_feats,   // [N, C, 9]
    const int32_t* __restrict__ node_species, // [N]
    const float* __restrict__ w3,           // [S, K3, C]
    const float* __restrict__ w2,           // [S, K2, C]
    const float* __restrict__ w1,           // [S, C]
    const int32_t* __restrict__ cg3_idx,    // [P3, 3]
    const int32_t* __restrict__ cg3_path,   // [P3]
    const float* __restrict__ cg3_val,      // [P3]
    const int32_t* __restrict__ cg2_idx,    // [P2, 2]
    const int32_t* __restrict__ cg2_path,   // [P2]
    const float* __restrict__ cg2_val,      // [P2]
    float* __restrict__ out,                // [N, C]
    int64_t N, int64_t C, int64_t K3, int64_t K2, int64_t P3, int64_t P2) {

    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = N * C;
    if (idx >= total) return;

    int64_t n = idx / C;
    int64_t c = idx % C;
    int32_t sp = node_species[n];

    const float* A = node_feats + (n * C + c) * 9;
    float a[9];
    #pragma unroll
    for (int m = 0; m < 9; ++m) a[m] = A[m];

    // Body-order 1
    float acc = w1[sp * C + c] * a[0];

    // Body-order 2
    for (int p = 0; p < P2; ++p) {
        int m1 = cg2_idx[p * 2 + 0];
        int m2 = cg2_idx[p * 2 + 1];
        int k  = cg2_path[p];
        float v = cg2_val[p];
        acc += v * w2[(sp * K2 + k) * C + c] * (a[m1] * a[m2]);
    }

    // Body-order 3
    for (int p = 0; p < P3; ++p) {
        int m1 = cg3_idx[p * 3 + 0];
        int m2 = cg3_idx[p * 3 + 1];
        int m3 = cg3_idx[p * 3 + 2];
        int k  = cg3_path[p];
        float v = cg3_val[p];
        acc += v * w3[(sp * K3 + k) * C + c] * (a[m1] * a[m2] * a[m3]);
    }

    out[n * C + c] = acc;
}

torch::Tensor mace_symmetric_contraction_cuda(
    torch::Tensor node_feats, torch::Tensor node_species,
    torch::Tensor w3, torch::Tensor w2, torch::Tensor w1,
    torch::Tensor cg3_idx, torch::Tensor cg3_path, torch::Tensor cg3_val,
    torch::Tensor cg2_idx, torch::Tensor cg2_path, torch::Tensor cg2_val) {
    int64_t N = node_feats.size(0);
    int64_t C = node_feats.size(1);
    int64_t K3 = w3.size(1);
    int64_t K2 = w2.size(1);
    int64_t P3 = cg3_idx.size(0);
    int64_t P2 = cg2_idx.size(0);
    auto out = torch::empty({N, C}, node_feats.options().dtype(torch::kFloat32));
    if (N == 0) return out;
    int threads = 256;
    int blocks = (int)((N * C + threads - 1) / threads);
    mace_sym_contract_kernel<<<blocks, threads>>>(
        node_feats.data_ptr<float>(), node_species.data_ptr<int32_t>(),
        w3.data_ptr<float>(), w2.data_ptr<float>(), w1.data_ptr<float>(),
        cg3_idx.data_ptr<int32_t>(), cg3_path.data_ptr<int32_t>(), cg3_val.data_ptr<float>(),
        cg2_idx.data_ptr<int32_t>(), cg2_path.data_ptr<int32_t>(), cg2_val.data_ptr<float>(),
        out.data_ptr<float>(), N, C, K3, K2, P3, P2);
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("mace_symmetric_contraction", &mace_symmetric_contraction_cuda, "MACE Symmetric Contraction CUDA");
}
