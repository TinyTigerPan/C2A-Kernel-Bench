#include "kernel_operator.h"
#include <cstdint>

using namespace AscendC;

extern "C" __global__ __aicore__ void moe_gather_pack_kernel(
    GM_ADDR x, GM_ADDR src_tok_idx, GM_ADDR send_buf, int64_t num_tokens, int64_t H) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    // Starter stub
}

void launch_moe_gather_pack(uint32_t blockDim, void* stream,
                            void* x, void* src_tok_idx, void* send_buf,
                            int64_t num_tokens, int64_t H) {
    moe_gather_pack_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(x), reinterpret_cast<uint8_t*>(src_tok_idx),
        reinterpret_cast<uint8_t*>(send_buf), num_tokens, H);
}
