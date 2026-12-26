#include <pybind11/pybind11.h>
#include <torch/extension.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include <algorithm>
#include <cstdint>

void launch_paged_cascade_shared_prefix(
    uint32_t blockDim, void* stream,
    void* q, void* prefix_k, void* prefix_v,
    void* suffix_k_cache, void* suffix_v_cache,
    void* page_table, void* suffix_lens, void* out,
    int32_t B, int32_t H_q, int32_t H_kv, int32_t D,
    int32_t S_pre, int32_t num_pages, int32_t page_size, int32_t max_pages,
    float sm_scale);

torch::Tensor paged_cascade_shared_prefix_op(
    torch::Tensor q, torch::Tensor prefix_k, torch::Tensor prefix_v,
    torch::Tensor suffix_k_cache, torch::Tensor suffix_v_cache,
    torch::Tensor page_table, torch::Tensor suffix_lens, double sm_scale) {
    int32_t B = static_cast<int32_t>(q.size(0));
    int32_t H_q = static_cast<int32_t>(q.size(1));
    int32_t D = static_cast<int32_t>(q.size(2));
    int32_t S_pre = static_cast<int32_t>(prefix_k.size(0));
    int32_t H_kv = static_cast<int32_t>(prefix_k.size(1));
    int32_t num_pages = static_cast<int32_t>(suffix_k_cache.size(0));
    int32_t page_size = static_cast<int32_t>(suffix_k_cache.size(1));
    int32_t max_pages = static_cast<int32_t>(page_table.size(1));

    auto out = torch::zeros_like(q);
    if (B == 0 || H_q == 0) {
        return out;
    }
    auto stream = c10_npu::getCurrentNPUStream().stream();
    uint32_t blockDim = static_cast<uint32_t>(std::min<int32_t>(B * H_kv, 40));
    launch_paged_cascade_shared_prefix(
        blockDim, stream,
        q.data_ptr(), prefix_k.data_ptr(), prefix_v.data_ptr(),
        suffix_k_cache.data_ptr(), suffix_v_cache.data_ptr(),
        page_table.data_ptr(), suffix_lens.data_ptr(), out.data_ptr(),
        B, H_q, H_kv, D, S_pre, num_pages, page_size, max_pages,
        static_cast<float>(sm_scale));
    return out;
}

PYBIND11_MODULE(c2a_ext, m) {
    m.def("paged_cascade_shared_prefix", &paged_cascade_shared_prefix_op, "Paged Cascade Shared-Prefix Attention Ascend C");
}
