#include "kernel_operator.h"
#include <cstdint>

using namespace AscendC;

extern "C" __global__ __aicore__ void fused_swiglu_kernel(
    GM_ADDR gate, GM_ADDR up, GM_ADDR out, int64_t total_elems) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    // Starter stub
}

void launch_fused_swiglu(uint32_t blockDim, void* stream,
                         void* gate, void* up, void* out, int64_t total_elems) {
    fused_swiglu_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(gate), reinterpret_cast<uint8_t*>(up),
        reinterpret_cast<uint8_t*>(out), total_elems);
}
