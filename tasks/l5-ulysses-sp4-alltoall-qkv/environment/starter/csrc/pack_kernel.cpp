#include "kernel_operator.h"
#include <cstdint>

extern "C" __global__ __aicore__ void ulysses_pack_kernel(
    GM_ADDR x_in, GM_ADDR send_out,
    int64_t BS, int64_t W, int64_t chunk_elems) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    // Starter stub
}

void launch_ulysses_pack(uint32_t blockDim, void* stream,
                         void* x_in, void* send_out,
                         int64_t BS, int64_t W, int64_t chunk_elems) {
    ulysses_pack_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(x_in), reinterpret_cast<uint8_t*>(send_out),
        BS, W, chunk_elems);
}
