#include <pybind11/pybind11.h>
#include <torch/extension.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include <algorithm>
#include <cstdint>

namespace py = pybind11;

void launch_deepseek_v4_qnorm_rope_kv(
    uint32_t blockDim, void* stream,
    void* q, void* kv, void* k_cache,
    void* slot_mapping, void* position_ids, void* cos_sin_cache,
    int64_t N, int64_t N_insert, int64_t H, int64_t cache_block_size,
    int64_t num_blocks, int64_t max_pos,
    int32_t apply_q_norm, float eps);

void deepseek_v4_qnorm_rope_kv_op(
    torch::Tensor q,
    torch::Tensor kv,
    torch::Tensor k_cache,
    torch::Tensor slot_mapping,
    torch::Tensor position_ids,
    torch::Tensor cos_sin_cache,
    double eps,
    int64_t cache_block_size,
    bool apply_q_norm) {
    int64_t N = q.size(0);
    if (N == 0) return;
    int64_t H = q.size(1);
    int64_t N_ins = slot_mapping.size(0);
    int64_t num_blocks = k_cache.size(0);
    int64_t max_pos = cos_sin_cache.size(0);
    int64_t total_slots = N * (H + 1);
    auto stream = c10_npu::getCurrentNPUStream().stream();
    uint32_t blockDim = static_cast<uint32_t>(std::min<int64_t>(total_slots, 40));
    void* sm_ptr = N_ins > 0 ? slot_mapping.data_ptr() : position_ids.data_ptr();
    launch_deepseek_v4_qnorm_rope_kv(
        blockDim, stream,
        q.data_ptr(), kv.data_ptr(), k_cache.data_ptr(),
        sm_ptr, position_ids.data_ptr(), cos_sin_cache.data_ptr(),
        N, N_ins, H, cache_block_size, num_blocks, max_pos,
        apply_q_norm ? 1 : 0, static_cast<float>(eps));
}

PYBIND11_MODULE(c2a_ext, m) {
    m.def("deepseek_v4_qnorm_rope_kv", &deepseek_v4_qnorm_rope_kv_op, "DeepSeek-V4 QNorm+RoPE+KV Insert Ascend C");
}
