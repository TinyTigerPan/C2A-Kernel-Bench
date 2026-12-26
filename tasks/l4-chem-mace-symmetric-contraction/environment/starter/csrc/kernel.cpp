#include "kernel_operator.h"
#include <cstdint>

extern "C" __global__ __aicore__ void mace_symmetric_contraction_kernel(
    GM_ADDR node_feats, GM_ADDR node_species,
    GM_ADDR w3, GM_ADDR w2, GM_ADDR w1,
    GM_ADDR cg3_idx, GM_ADDR cg3_path, GM_ADDR cg3_val,
    GM_ADDR cg2_idx, GM_ADDR cg2_path, GM_ADDR cg2_val,
    GM_ADDR out,
    int64_t N, int64_t C, int64_t S, int64_t K3, int64_t K2, int64_t P3, int64_t P2) {
    // Starter stub - implement MACE high-body-order symmetric contraction in Ascend C
}

void launch_mace_symmetric_contraction(
    uint32_t blockDim, void* stream,
    void* node_feats, void* node_species,
    void* w3, void* w2, void* w1,
    void* cg3_idx, void* cg3_path, void* cg3_val,
    void* cg2_idx, void* cg2_path, void* cg2_val,
    void* out,
    int64_t N, int64_t C, int64_t S, int64_t K3, int64_t K2, int64_t P3, int64_t P2) {
    mace_symmetric_contraction_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(node_feats), reinterpret_cast<uint8_t*>(node_species),
        reinterpret_cast<uint8_t*>(w3), reinterpret_cast<uint8_t*>(w2), reinterpret_cast<uint8_t*>(w1),
        reinterpret_cast<uint8_t*>(cg3_idx), reinterpret_cast<uint8_t*>(cg3_path), reinterpret_cast<uint8_t*>(cg3_val),
        reinterpret_cast<uint8_t*>(cg2_idx), reinterpret_cast<uint8_t*>(cg2_path), reinterpret_cast<uint8_t*>(cg2_val),
        reinterpret_cast<uint8_t*>(out), N, C, S, K3, K2, P3, P2);
}
