#include <pybind11/pybind11.h>
#include <torch/extension.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include <cstdint>

void launch_flex_block_mask_attn(
    uint32_t blockDim, void* stream,
    void* q, void* k, void* v, void* kv_num_blocks, void* kv_indices, void* alibi_slopes, void* out,
    int32_t B, int32_t H, int32_t S, int32_t D, int32_t n_blks, int32_t max_kv_blks, float sm_scale);

torch::Tensor flex_block_mask_attn_op(
    torch::Tensor q, torch::Tensor k, torch::Tensor v,
    torch::Tensor kv_num_blocks, torch::Tensor kv_indices,
    torch::Tensor alibi_slopes, double sm_scale) {
    int32_t B = static_cast<int32_t>(q.size(0));
    int32_t H = static_cast<int32_t>(q.size(1));
    int32_t S = static_cast<int32_t>(q.size(2));
    int32_t D = static_cast<int32_t>(q.size(3));
    int32_t n_blks = S / 64;
    int32_t max_kv_blks = static_cast<int32_t>(kv_indices.size(3));
    auto out = torch::empty_like(q);
    int64_t total_qblks = static_cast<int64_t>(B) * H * n_blks;
    if (total_qblks == 0) return out;
    auto stream = c10_npu::getCurrentNPUStream().stream();
    uint32_t blockDim = static_cast<uint32_t>(std::min<int64_t>(total_qblks, 40));
    launch_flex_block_mask_attn(
        blockDim, stream,
        q.data_ptr(), k.data_ptr(), v.data_ptr(),
        kv_num_blocks.data_ptr(), kv_indices.data_ptr(), alibi_slopes.data_ptr(), out.data_ptr(),
        B, H, S, D, n_blks, max_kv_blks, static_cast<float>(sm_scale));
    return out;
}

PYBIND11_MODULE(c2a_ext, m) {
    m.def("flex_block_mask_attn", &flex_block_mask_attn_op, "FlexAttention Block-Sparse ALiBi Ascend C");
}
