#include "kernel_operator.h"
#include <cstdint>

extern "C" __global__ __aicore__ void ulysses_unpack_rope_kernel(
    GM_ADDR recv_in, GM_ADDR cos_in, GM_ADDR sin_in, GM_ADDR y_out,
    int64_t W, int64_t B, int64_t S_loc, int64_t H_loc, int64_t D) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    // Starter stub
}

void launch_ulysses_unpack_rope(uint32_t blockDim, void* stream,
                                void* recv_in, void* cos_in, void* sin_in, void* y_out,
                                int64_t W, int64_t B, int64_t S_loc, int64_t H_loc, int64_t D) {
    ulysses_unpack_rope_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(recv_in), reinterpret_cast<uint8_t*>(cos_in),
        reinterpret_cast<uint8_t*>(sin_in), reinterpret_cast<uint8_t*>(y_out),
        W, B, S_loc, H_loc, D);
}
