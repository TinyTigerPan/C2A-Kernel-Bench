#include <pybind11/pybind11.h>
#include <torch/extension.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include <algorithm>
#include <cstdint>
#include <vector>

namespace py = pybind11;

void launch_fmm_m2l_translation(
    uint32_t blockDim, void* stream,
    void* M_re, void* M_im, void* interact_src, void* interact_type,
    void* T_re, void* T_im, void* L_re, void* L_im,
    int64_t N_src, int64_t N_tgt, int32_t K, int64_t T_ops);

std::vector<torch::Tensor> fmm_m2l_translation_op(
    torch::Tensor M_re, torch::Tensor M_im,
    torch::Tensor interact_src, torch::Tensor interact_type,
    torch::Tensor T_re, torch::Tensor T_im) {
    int64_t N_src = M_re.size(0);
    int64_t N_tgt = interact_src.size(0);
    int32_t K = static_cast<int32_t>(interact_src.size(1));
    int64_t T_ops = T_re.size(0);
    auto L_re = torch::empty({N_tgt, 16}, M_re.options().dtype(torch::kFloat32));
    auto L_im = torch::empty({N_tgt, 16}, M_re.options().dtype(torch::kFloat32));
    if (N_tgt == 0) return {L_re, L_im};
    auto stream = c10_npu::getCurrentNPUStream().stream();
    uint32_t blockDim = static_cast<uint32_t>(std::min<int64_t>(N_tgt, 40));
    launch_fmm_m2l_translation(
        blockDim, stream,
        M_re.data_ptr(), M_im.data_ptr(),
        interact_src.data_ptr(), interact_type.data_ptr(),
        T_re.data_ptr(), T_im.data_ptr(),
        L_re.data_ptr(), L_im.data_ptr(),
        N_src, N_tgt, K, T_ops);
    return {L_re, L_im};
}

PYBIND11_MODULE(c2a_ext, m) {
    m.def("fmm_m2l_translation", &fmm_m2l_translation_op, "FMM Complex M2L Translation Ascend C");
}
