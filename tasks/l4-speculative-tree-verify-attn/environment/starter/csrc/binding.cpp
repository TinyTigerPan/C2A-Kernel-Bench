#include <pybind11/pybind11.h>
#include <torch/extension.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include <algorithm>
#include <cstdint>

void launch_speculative_tree_verify_attn(
    uint32_t blockDim, void* stream,
    void* q, void* k_ctx, void* v_ctx, void* k_tree, void* v_tree,
    void* tree_mask_bits, void* out,
    int32_t B, int32_t H_q, int32_t H_kv, int32_t S_ctx, int32_t T_tree,
    int32_t D, int32_t n_words, float sm_scale);

torch::Tensor speculative_tree_verify_attn_op(
    torch::Tensor q, torch::Tensor k_ctx, torch::Tensor v_ctx,
    torch::Tensor k_tree, torch::Tensor v_tree,
    torch::Tensor tree_mask_bits, double sm_scale) {
    int32_t B = static_cast<int32_t>(q.size(0));
    int32_t H_q = static_cast<int32_t>(q.size(1));
    int32_t T_tree = static_cast<int32_t>(q.size(2));
    int32_t D = static_cast<int32_t>(q.size(3));
    int32_t H_kv = static_cast<int32_t>(k_ctx.size(1));
    int32_t S_ctx = static_cast<int32_t>(k_ctx.size(2));
    int32_t n_words = static_cast<int32_t>(tree_mask_bits.size(2));

    auto out = torch::empty_like(q);
    if (B == 0 || H_q == 0 || T_tree == 0) {
        return out;
    }
    int32_t q_blocks = (T_tree + 7) / 8;
    int32_t total_tasks = B * H_q * q_blocks;
    auto stream = c10_npu::getCurrentNPUStream().stream();
    uint32_t blockDim = static_cast<uint32_t>(std::min<int32_t>(total_tasks, 40));
    launch_speculative_tree_verify_attn(
        blockDim, stream,
        q.data_ptr(), k_ctx.data_ptr(), v_ctx.data_ptr(),
        k_tree.data_ptr(), v_tree.data_ptr(), tree_mask_bits.data_ptr(),
        out.data_ptr(),
        B, H_q, H_kv, S_ctx, T_tree, D, n_words, static_cast<float>(sm_scale));
    return out;
}

PYBIND11_MODULE(c2a_ext, m) {
    m.def("speculative_tree_verify_attn", &speculative_tree_verify_attn_op, "Speculative Tree Verify Attention Ascend C");
}
