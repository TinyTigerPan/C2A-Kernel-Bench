#include <pybind11/pybind11.h>
#include <torch/extension.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include <cstdint>
#include <tuple>

void launch_vp_ce_max_target(
    uint32_t blockDim, void* stream,
    void* vocab_logits, void* targets,
    void* local_max, void* local_target_logit,
    int64_t M, int64_t V_local, int64_t vocab_start, int64_t vocab_end,
    int64_t ignore_index);

void launch_vp_ce_sumexp(
    uint32_t blockDim, void* stream,
    void* vocab_logits, void* global_max, void* local_sum_exp,
    int64_t M, int64_t V_local);

void launch_vp_ce_finalize(
    uint32_t blockDim, void* stream,
    void* targets, void* global_max, void* global_sum_exp,
    void* target_logit, void* loss_out,
    int64_t M, int64_t ignore_index);

std::tuple<torch::Tensor, torch::Tensor> vp_ce_max_target_op(
    torch::Tensor vocab_logits, torch::Tensor targets,
    int64_t rank, int64_t ignore_index) {
    auto opts = vocab_logits.options().dtype(torch::kFloat32);
    int64_t M = vocab_logits.size(0);
    return {torch::empty({M}, opts), torch::empty({M}, opts)};
}

torch::Tensor vp_ce_sumexp_op(torch::Tensor vocab_logits, torch::Tensor global_max) {
    auto opts = vocab_logits.options().dtype(torch::kFloat32);
    return torch::empty({vocab_logits.size(0)}, opts);
}

torch::Tensor vp_ce_finalize_op(
    torch::Tensor targets, torch::Tensor global_max,
    torch::Tensor global_sum_exp, torch::Tensor target_logit,
    int64_t ignore_index) {
    return torch::empty_like(global_max);
}

PYBIND11_MODULE(c2a_ext, m) {
    m.def("vp_ce_max_target", &vp_ce_max_target_op, "Vocab-Parallel CE local max and target logit");
    m.def("vp_ce_sumexp", &vp_ce_sumexp_op, "Vocab-Parallel CE local sum_exp");
    m.def("vp_ce_finalize", &vp_ce_finalize_op, "Vocab-Parallel CE finalize loss");
}
