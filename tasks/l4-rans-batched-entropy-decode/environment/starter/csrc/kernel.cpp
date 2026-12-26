#include "kernel_operator.h"
#include <cstdint>

using namespace AscendC;

extern "C" __global__ __aicore__ void rans_decode_kernel(
    GM_ADDR stream_bytes, GM_ADDR init_state, GM_ADDR stream_pos, GM_ADDR cdf, GM_ADDR symbols,
    int32_t B, int32_t max_bytes, int32_t n_syms) {
    // TODO: Implement batched rANS entropy decoding with 4096-entry UB LUT
}

void launch_rans_decode(
    uint32_t blockDim, void* stream,
    void* stream_bytes, void* init_state, void* stream_pos, void* cdf, void* symbols,
    int32_t B, int32_t max_bytes, int32_t n_syms) {
    rans_decode_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(stream_bytes),
        reinterpret_cast<uint8_t*>(init_state),
        reinterpret_cast<uint8_t*>(stream_pos),
        reinterpret_cast<uint8_t*>(cdf),
        reinterpret_cast<uint8_t*>(symbols),
        B, max_bytes, n_syms);
}
