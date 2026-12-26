#include <pybind11/pybind11.h>
#include <torch/extension.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include <algorithm>
#include <cstdint>

namespace py = pybind11;

void launch_minimax_m3_qknorm_rope_kv(
    uint32_t blockDim, void* stream,
    void* qkv, void* q_nw, void* k_nw, void* iq_nw, void* ik_nw,
    void* cos_sin, void* positions, void* slot_map,
    void* q_out, void* index_q_out, void* k_cache, void* v_cache, void* index_k_cache,
    int64_t M, int64_t n_q, int64_t n_kv, int64_t n_iq,
    int64_t rotary_dim, int64_t block_size, float eps);

void minimax_m3_qknorm_rope_kv_op(
    torch::Tensor qkv,
    torch::Tensor q_norm_w,
    torch::Tensor k_norm_w,
    torch::Tensor iq_norm_w,
    torch::Tensor ik_norm_w,
    torch::Tensor cos_sin_cache,
    torch::Tensor positions,
    torch::Tensor slot_mapping,
    torch::Tensor q_out,
    torch::Tensor index_q_out,
    torch::Tensor k_cache,
    torch::Tensor v_cache,
    torch::Tensor index_k_cache,
    int64_t n_q,
    int64_t n_kv,
    int64_t n_iq,
    int64_t rotary_dim,
    double eps) {
    int64_t M = qkv.size(0);
    if (M == 0) return;
    int64_t block_size = k_cache.size(2);
    auto stream = c10_npu::getCurrentNPUStream().stream();
    uint32_t blockDim = static_cast<uint32_t>(std::min<int64_t>(M, 40));
    launch_minimax_m3_qknorm_rope_kv(
        blockDim, stream,
        qkv.data_ptr(), q_norm_w.data_ptr(), k_norm_w.data_ptr(),
        iq_norm_w.data_ptr(), ik_norm_w.data_ptr(),
        cos_sin_cache.data_ptr(), positions.data_ptr(), slot_mapping.data_ptr(),
        q_out.data_ptr(), index_q_out.data_ptr(),
        k_cache.data_ptr(), v_cache.data_ptr(), index_k_cache.data_ptr(),
        M, n_q, n_kv, n_iq, rotary_dim, block_size, static_cast<float>(eps));
}

PYBIND11_MODULE(c2a_ext, m) {
    m.def("minimax_m3_qknorm_rope_kv", &minimax_m3_qknorm_rope_kv_op, "MiniMax-M3 QKNorm RoPE KV Ascend C");
}
