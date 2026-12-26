#include <pybind11/pybind11.h>
#include <torch/extension.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include <algorithm>
#include <cstdint>

namespace py = pybind11;

void launch_inkling2_conv_mix(
    uint32_t blockDim, void* stream,
    void* x, void* cache, void* conv_weight,
    void* positions, void* seq_idx, void* slots,
    void* block_table, void* query_start,
    void* residual, void* addend, void* conv_out,
    void* stack, void* last, void* queries, void* norm_weight, void* out,
    int64_t T, int64_t D, int64_t N_stack, int64_t Q,
    int64_t num_blocks, int64_t num_heads, int64_t block_size, int64_t head_dim,
    int64_t num_reqs, int64_t max_blocks,
    int64_t stream_offset, int64_t stream_width,
    int32_t has_res, int32_t has_add, int32_t has_last, int32_t has_norm,
    float conv_scale, float eps, float norm_eps);

void inkling2_conv_mix_op(
    torch::Tensor x,
    torch::Tensor cache,
    torch::Tensor conv_weight,
    torch::Tensor positions,
    torch::Tensor seq_idx,
    torch::Tensor slots,
    torch::Tensor block_table,
    torch::Tensor query_start,
    int64_t stream_offset,
    int64_t stream_width,
    double conv_scale,
    c10::optional<torch::Tensor> residual,
    c10::optional<torch::Tensor> addend,
    torch::Tensor conv_out,
    torch::Tensor stack,
    c10::optional<torch::Tensor> last,
    torch::Tensor queries,
    c10::optional<torch::Tensor> norm_weight,
    double eps,
    double norm_eps,
    torch::Tensor out) {
    int64_t T = x.size(0);
    if (T == 0) return;
    int64_t D = x.size(1);
    int64_t N_stack = stack.size(0);
    int64_t Q = queries.size(0);
    int64_t num_blocks = cache.size(0);
    int64_t num_heads = cache.size(1);
    int64_t block_size = cache.size(2);
    int64_t head_dim = cache.size(3);
    int64_t num_reqs = block_table.size(0);
    int64_t max_blocks = block_table.size(1);

    TORCH_CHECK(stream_width > 0, "stream_width must be positive");
    TORCH_CHECK(stream_offset >= 0, "stream_offset must be non-negative");
    TORCH_CHECK(D == num_heads * stream_width, "D must equal num_heads * stream_width");
    TORCH_CHECK(stream_offset + stream_width <= head_dim, "stream_offset + stream_width must be <= head_dim");

    auto stream = c10_npu::getCurrentNPUStream().stream();
    uint32_t blockDim = static_cast<uint32_t>(std::min<int64_t>(T, 40));

    void* res_ptr = residual.has_value() ? residual->data_ptr() : x.data_ptr();
    void* add_ptr = addend.has_value() ? addend->data_ptr() : x.data_ptr();
    void* last_ptr = last.has_value() ? last->data_ptr() : x.data_ptr();
    void* nw_ptr = norm_weight.has_value() ? norm_weight->data_ptr() : conv_weight.data_ptr();

    launch_inkling2_conv_mix(
        blockDim, stream,
        x.data_ptr(), cache.data_ptr(), conv_weight.data_ptr(),
        positions.data_ptr(), seq_idx.data_ptr(), slots.data_ptr(),
        block_table.data_ptr(), query_start.data_ptr(),
        res_ptr, add_ptr, conv_out.data_ptr(),
        stack.data_ptr(), last_ptr, queries.data_ptr(), nw_ptr, out.data_ptr(),
        T, D, N_stack, Q,
        num_blocks, num_heads, block_size, head_dim,
        num_reqs, max_blocks,
        stream_offset, stream_width,
        residual.has_value() ? 1 : 0,
        addend.has_value() ? 1 : 0,
        last.has_value() ? 1 : 0,
        norm_weight.has_value() ? 1 : 0,
        static_cast<float>(conv_scale), static_cast<float>(eps), static_cast<float>(norm_eps));
}

PYBIND11_MODULE(c2a_ext, m) {
    m.def("inkling2_conv_mix", &inkling2_conv_mix_op, "Inkling2 Conv Mix Ascend C");
}
