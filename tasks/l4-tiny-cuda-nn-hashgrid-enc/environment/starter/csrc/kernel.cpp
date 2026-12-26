#include "kernel_operator.h"
#include <cstdint>

extern "C" __global__ __aicore__ void hashgrid_encode_kernel(
    GM_ADDR coords, GM_ADDR embeddings, GM_ADDR resolutions, GM_ADDR out,
    int32_t N, int32_t L, int32_t T_hash) {
    // Starter stub: implement Ascend C 3D Multi-Resolution Hash-Grid Encoding here.
}

void launch_hashgrid_encode(
    uint32_t blockDim, void* stream,
    void* coords, void* embeddings, void* resolutions, void* out,
    int32_t N, int32_t L, int32_t T_hash) {
    hashgrid_encode_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(coords), reinterpret_cast<uint8_t*>(embeddings),
        reinterpret_cast<uint8_t*>(resolutions), reinterpret_cast<uint8_t*>(out),
        N, L, T_hash);
}
