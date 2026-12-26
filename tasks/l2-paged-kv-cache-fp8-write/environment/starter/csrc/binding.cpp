#include <pybind11/pybind11.h>
#include <torch/extension.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include <cstdint>
#include <tuple>

void launch_paged_kv_cache_int8_write(
    uint32_t blockDim, void* stream,
    void* key, void* value,
    void* k_cache, void* v_cache,
    void* k_scale, void* v_scale,
    void* slot_mapping,
    int64_t T, int64_t Hk, int64_t D, int64_t BlockSize);

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor> paged_kv_cache_int8_write_op(
    torch::Tensor key, torch::Tensor value,
    torch::Tensor k_cache, torch::Tensor v_cache,
    torch::Tensor k_scale, torch::Tensor v_scale,
    torch::Tensor slot_mapping) {
    TORCH_CHECK(false, "Not implemented yet");
}

PYBIND11_MODULE(c2a_ext, m) {
    m.def("paged_kv_cache_int8_write", &paged_kv_cache_int8_write_op, "Ascend C Paged KV-Cache INT8 Write");
}
