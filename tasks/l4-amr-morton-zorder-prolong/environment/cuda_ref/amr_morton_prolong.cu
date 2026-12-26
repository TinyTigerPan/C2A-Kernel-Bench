#include <cuda_runtime.h>
#include <cstdint>
#include <cmath>

__device__ __forceinline__ uint64_t split3_21(uint32_t a) {
    uint64_t x = a & 0x1fffffu;
    x = (x | (x << 32)) & 0x1f00000000ffffULL;
    x = (x | (x << 16)) & 0x1f0000ff0000ffULL;
    x = (x | (x << 8))  & 0x100f00f00f00f00fULL;
    x = (x | (x << 4))  & 0x10c30c30c30c30c3ULL;
    x = (x | (x << 2))  & 0x1249249249249249ULL;
    return x;
}

__device__ __forceinline__ int64_t morton3d_encode(int32_t x, int32_t y, int32_t z) {
    return static_cast<int64_t>(split3_21(x) | (split3_21(y) << 1) | (split3_21(z) << 2));
}

__device__ __forceinline__ int32_t bsearch_code(const int64_t* __restrict__ codes, int32_t N, int64_t key) {
    int32_t lo = 0, hi = N - 1;
    while (lo <= hi) {
        int32_t mid = (lo + hi) >> 1;
        int64_t v = codes[mid];
        if (v == key) return mid;
        if (v < key) lo = mid + 1;
        else hi = mid - 1;
    }
    return -1;
}

__device__ __forceinline__ float minmod(float a, float b) {
    float p = a * b;
    if (p > 0.0f) {
        float aa = fabsf(a);
        float ab = fabsf(b);
        float m = (aa < ab) ? aa : ab;
        return (a > 0.0f) ? m : -m;
    }
    return 0.0f;
}

__global__ void amr_morton_prolong_kernel(
    const int64_t* __restrict__ sorted_codes,
    const float* __restrict__ coarse_u,
    const int32_t* __restrict__ query_coords,
    float* __restrict__ fine_u,
    int32_t N, int32_t Q, int32_t C) {
    int32_t q = blockIdx.x * blockDim.x + threadIdx.x;
    if (q >= Q) return;

    int32_t fx = query_coords[q * 3 + 0];
    int32_t fy = query_coords[q * 3 + 1];
    int32_t fz = query_coords[q * 3 + 2];
    int32_t cx = fx >> 1;
    int32_t cy = fy >> 1;
    int32_t cz = fz >> 1;

    constexpr int32_t MAX_C = (1 << 21) - 1;
    int32_t ic = (cx >= 0 && cx <= MAX_C && cy >= 0 && cy <= MAX_C && cz >= 0 && cz <= MAX_C)
                 ? bsearch_code(sorted_codes, N, morton3d_encode(cx, cy, cz)) : -1;
    if (ic < 0) {
        for (int32_t c = 0; c < C; ++c) fine_u[static_cast<int64_t>(q) * C + c] = 0.0f;
        return;
    }

    int32_t ixm = (cx > 0)     ? bsearch_code(sorted_codes, N, morton3d_encode(cx - 1, cy, cz)) : -1;
    int32_t ixp = (cx < MAX_C) ? bsearch_code(sorted_codes, N, morton3d_encode(cx + 1, cy, cz)) : -1;
    int32_t iym = (cy > 0)     ? bsearch_code(sorted_codes, N, morton3d_encode(cx, cy - 1, cz)) : -1;
    int32_t iyp = (cy < MAX_C) ? bsearch_code(sorted_codes, N, morton3d_encode(cx, cy + 1, cz)) : -1;
    int32_t izm = (cz > 0)     ? bsearch_code(sorted_codes, N, morton3d_encode(cx, cy, cz - 1)) : -1;
    int32_t izp = (cz < MAX_C) ? bsearch_code(sorted_codes, N, morton3d_encode(cx, cy, cz + 1)) : -1;

    if (ixm < 0) ixm = ic;
    if (ixp < 0) ixp = ic;
    if (iym < 0) iym = ic;
    if (iyp < 0) iyp = ic;
    if (izm < 0) izm = ic;
    if (izp < 0) izp = ic;

    float sx_sign = (fx & 1) ? 1.0f : -1.0f;
    float sy_sign = (fy & 1) ? 1.0f : -1.0f;
    float sz_sign = (fz & 1) ? 1.0f : -1.0f;

    const float* uc_ptr  = coarse_u + static_cast<int64_t>(ic)  * C;
    const float* uxm_ptr = coarse_u + static_cast<int64_t>(ixm) * C;
    const float* uxp_ptr = coarse_u + static_cast<int64_t>(ixp) * C;
    const float* uym_ptr = coarse_u + static_cast<int64_t>(iym) * C;
    const float* uyp_ptr = coarse_u + static_cast<int64_t>(iyp) * C;
    const float* uzm_ptr = coarse_u + static_cast<int64_t>(izm) * C;
    const float* uzp_ptr = coarse_u + static_cast<int64_t>(izp) * C;
    float* out_ptr = fine_u + static_cast<int64_t>(q) * C;

    for (int32_t c = 0; c < C; ++c) {
        float uc = uc_ptr[c];
        float gx = minmod(uc - uxm_ptr[c], uxp_ptr[c] - uc);
        float gy = minmod(uc - uym_ptr[c], uyp_ptr[c] - uc);
        float gz = minmod(uc - uzm_ptr[c], uzp_ptr[c] - uc);
        out_ptr[c] = uc + 0.25f * (sx_sign * gx + sy_sign * gy + sz_sign * gz);
    }
}

extern "C" void launch_amr_morton_prolong(
    const int64_t* sorted_codes, const float* coarse_u, const int32_t* query_coords,
    float* fine_u, int32_t N, int32_t Q, int32_t C, cudaStream_t stream) {
    if (Q <= 0 || C <= 0) return;
    int32_t threads = 256;
    int32_t blocks = (Q + threads - 1) / threads;
    amr_morton_prolong_kernel<<<blocks, threads, 0, stream>>>(
        sorted_codes, coarse_u, query_coords, fine_u, N, Q, C);
}
