#include <pybind11/pybind11.h>
#include <torch/extension.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include <cstdint>

namespace py = pybind11;

void launch_alphafold_fape_loss(
    uint32_t blockDim, void* stream,
    void* R_pred, void* t_pred, void* x_pred,
    void* R_true, void* t_true, void* x_true,
    void* out, int32_t B, int32_t N, float clamp_dist, float eps);

torch::Tensor alphafold_fape_loss_op(
    torch::Tensor R_pred, torch::Tensor t_pred, torch::Tensor x_pred,
    torch::Tensor R_true, torch::Tensor t_true, torch::Tensor x_true,
    double clamp_dist, double eps) {
    int32_t B = static_cast<int32_t>(R_pred.size(0));
    int32_t N = static_cast<int32_t>(R_pred.size(1));
    auto out = torch::empty({B, N}, R_pred.options().dtype(torch::kFloat32));
    if (B == 0 || N == 0) return out;
    auto stream = c10_npu::getCurrentNPUStream().stream();
    int32_t tiles = B * ((N + 7) / 8);
    uint32_t blockDim = static_cast<uint32_t>(tiles < 40 ? tiles : 40);
    if (blockDim == 0) blockDim = 1;
    launch_alphafold_fape_loss(
        blockDim, stream,
        R_pred.data_ptr(), t_pred.data_ptr(), x_pred.data_ptr(),
        R_true.data_ptr(), t_true.data_ptr(), x_true.data_ptr(),
        out.data_ptr(), B, N, static_cast<float>(clamp_dist), static_cast<float>(eps));
    return out;
}

PYBIND11_MODULE(c2a_ext, m) {
    m.def("alphafold_fape_loss", &alphafold_fape_loss_op, "AlphaFold3 FAPE Loss Ascend C");
}
