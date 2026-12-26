#include <pybind11/pybind11.h>
#include <torch/extension.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include <cstdint>
#include <tuple>

void launch_viterbi_log_crf(
    uint32_t blockDim, void* stream,
    void* trans_scores, void* init_scores, void* backptr_ws,
    void* best_path, void* best_score,
    int32_t B, int32_t T, int32_t S);

std::tuple<torch::Tensor, torch::Tensor> viterbi_log_crf_decode_op(
    torch::Tensor trans_scores,
    torch::Tensor init_scores) {
    int32_t B = static_cast<int32_t>(trans_scores.size(0));
    int32_t T = static_cast<int32_t>(trans_scores.size(1));
    int32_t S = static_cast<int32_t>(trans_scores.size(2));
    auto best_path = torch::empty({B, T}, torch::TensorOptions().dtype(torch::kInt32).device(trans_scores.device()));
    auto best_score = torch::empty({B}, init_scores.options());
    if (B == 0) return {best_path, best_score};
    auto backptr_ws = torch::empty({B, T, S}, torch::TensorOptions().dtype(torch::kInt32).device(trans_scores.device()));
    auto stream = c10_npu::getCurrentNPUStream().stream();
    uint32_t blockDim = static_cast<uint32_t>(std::min<int32_t>(B, 40));
    launch_viterbi_log_crf(
        blockDim, stream,
        trans_scores.data_ptr(), init_scores.data_ptr(), backptr_ws.data_ptr(),
        best_path.data_ptr(), best_score.data_ptr(),
        B, T, S);
    return {best_path, best_score};
}

PYBIND11_MODULE(c2a_ext, m) {
    m.def("viterbi_log_crf_decode", &viterbi_log_crf_decode_op, "Viterbi Log-Space CRF Decode Ascend C");
}
