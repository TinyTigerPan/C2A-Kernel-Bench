#include "kernel_operator.h"
#include <cstdint>

using namespace AscendC;

extern "C" __global__ __aicore__ void routing_stub_kernel(GM_ADDR topk_w_gm, GM_ADDR logits_gm) {
    // TODO: Implement Ascend C kernel for muse_spark_routing
}

void launch_muse_spark_routing(void* stream, void* topk_w, void* logits) {
    routing_stub_kernel<<<1, nullptr, stream>>>(topk_w, logits);
}
