#include "kernel_operator.h"
#include <cstdint>

using namespace AscendC;

extern "C" __global__ __aicore__ void paged_kv_stub_kernel(GM_ADDR k_cache) {
    // TODO: Implement Ascend C paged KV-cache dynamic per-head INT8 quantization + scatter write
}

void launch_paged_kv_cache_int8_write(
    uint32_t blockDim, void* stream,
    void* key, void* value,
    void* k_cache, void* v_cache,
    void* k_scale, void* v_scale,
    void* slot_mapping,
    int64_t T, int64_t Hk, int64_t D, int64_t BlockSize) {
    paged_kv_stub_kernel<<<1, nullptr, stream>>>(reinterpret_cast<uint8_t*>(k_cache));
}
