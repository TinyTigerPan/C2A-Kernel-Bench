#include <pybind11/pybind11.h>
#include <torch/extension.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include <algorithm>
#include <cstdint>

namespace py = pybind11;

void launch_mace_symmetric_contraction(
    uint32_t blockDim, void* stream,
    void* node_feats, void* node_species,
    void* w3, void* w2, void* w1,
    void* cg3_idx, void* cg3_path, void* cg3_val,
    void* cg2_idx, void* cg2_path, void* cg2_val,
    void* out,
    int64_t N, int64_t C, int64_t S, int64_t K3, int64_t K2, int64_t P3, int64_t P2);

torch::Tensor mace_symmetric_contraction_op(
    torch::Tensor node_feats, torch::Tensor node_species,
    torch::Tensor w3, torch::Tensor w2, torch::Tensor w1,
    torch::Tensor cg3_idx, torch::Tensor cg3_path, torch::Tensor cg3_val,
    torch::Tensor cg2_idx, torch::Tensor cg2_path, torch::Tensor cg2_val) {
    int64_t N = node_feats.size(0);
    int64_t C = node_feats.size(1);
    int64_t S = w1.size(0);
    int64_t K3 = w3.size(1);
    int64_t K2 = w2.size(1);
    int64_t P3 = cg3_idx.size(0);
    int64_t P2 = cg2_idx.size(0);
    auto out = torch::empty({N, C}, node_feats.options().dtype(torch::kFloat32));
    if (N == 0) return out;
    auto stream = c10_npu::getCurrentNPUStream().stream();
    uint32_t blockDim = static_cast<uint32_t>(std::min<int64_t>(N, 40));
    launch_mace_symmetric_contraction(
        blockDim, stream,
        node_feats.data_ptr(), node_species.data_ptr(),
        w3.data_ptr(), w2.data_ptr(), w1.data_ptr(),
        cg3_idx.data_ptr(), cg3_path.data_ptr(), cg3_val.data_ptr(),
        cg2_idx.data_ptr(), cg2_path.data_ptr(), cg2_val.data_ptr(),
        out.data_ptr(), N, C, S, K3, K2, P3, P2);
    return out;
}

PYBIND11_MODULE(c2a_ext, m) {
    m.def("mace_symmetric_contraction", &mace_symmetric_contraction_op, "MACE Symmetric Contraction Ascend C");
}
