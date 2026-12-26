#include <pybind11/pybind11.h>
#include <torch/extension.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include <algorithm>
#include <cstdint>

namespace py = pybind11;

void launch_moe_align_block_size(
    uint32_t blockDim, void* stream,
    void* topk_ids, void* sorted_token_ids, void* expert_ids,
    void* num_tokens_post_pad, void* cumsum_ws,
    int32_t numel, int32_t num_experts, int32_t block_size,
    int32_t max_num_tokens_padded, int32_t max_num_m_blocks);

void moe_align_block_size_op(
    torch::Tensor topk_ids,
    int64_t num_experts,
    int64_t block_size,
    torch::Tensor sorted_token_ids,
    torch::Tensor expert_ids,
    torch::Tensor num_tokens_post_pad) {
    int32_t numel = static_cast<int32_t>(topk_ids.numel());
    int32_t max_pad = static_cast<int32_t>(sorted_token_ids.size(0));
    int32_t max_blk = static_cast<int32_t>(expert_ids.size(0));
    auto cumsum_ws = torch::empty({num_experts + 1}, topk_ids.options().dtype(torch::kInt32));
    auto stream = c10_npu::getCurrentNPUStream().stream();
    uint32_t blockDim = static_cast<uint32_t>(std::min<int64_t>(std::max<int64_t>(num_experts, 1), 40));
    void* tk_ptr = numel > 0 ? topk_ids.data_ptr() : sorted_token_ids.data_ptr();
    launch_moe_align_block_size(
        blockDim, stream,
        tk_ptr, sorted_token_ids.data_ptr(), expert_ids.data_ptr(),
        num_tokens_post_pad.data_ptr(), cumsum_ws.data_ptr(),
        numel, static_cast<int32_t>(num_experts), static_cast<int32_t>(block_size),
        max_pad, max_blk);
}

PYBIND11_MODULE(c2a_ext, m) {
    m.def("moe_align_block_size", &moe_align_block_size_op, "MoE Align Block Size Ascend C");
}
