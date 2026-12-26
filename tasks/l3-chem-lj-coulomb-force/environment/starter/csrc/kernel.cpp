#include "kernel_operator.h"
#include <cstdint>

extern "C" __global__ __aicore__ void lj_coulomb_force_kernel(
    GM_ADDR pos, GM_ADDR charges, GM_ADDR sigma, GM_ADDR epsilon, GM_ADDR nbr_idx,
    GM_ADDR forces, GM_ADDR energy,
    int64_t N, int32_t max_nbr,
    float box_x, float box_y, float box_z,
    float rcut, float k_rf, float c_rf, float coulomb_const) {
    // Starter stub: implement Ascend C LJ 12-6 + Reaction-Field Coulomb kernel here.
}

void launch_lj_coulomb_force(
    uint32_t blockDim, void* stream,
    void* pos, void* charges, void* sigma, void* epsilon, void* nbr_idx,
    void* forces, void* energy,
    int64_t N, int32_t max_nbr,
    float box_x, float box_y, float box_z,
    float rcut, float k_rf, float c_rf, float coulomb_const) {
    lj_coulomb_force_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(pos), reinterpret_cast<uint8_t*>(charges),
        reinterpret_cast<uint8_t*>(sigma), reinterpret_cast<uint8_t*>(epsilon),
        reinterpret_cast<uint8_t*>(nbr_idx), reinterpret_cast<uint8_t*>(forces),
        reinterpret_cast<uint8_t*>(energy), N, max_nbr,
        box_x, box_y, box_z, rcut, k_rf, c_rf, coulomb_const);
}
