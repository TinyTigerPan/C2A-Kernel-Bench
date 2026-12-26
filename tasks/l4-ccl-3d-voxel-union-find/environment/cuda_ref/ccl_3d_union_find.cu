#include <cuda_runtime.h>
#include <cstdint>

// Allegretti 2019 3D Union-Find CCL with non-atomic coherent loads (__ldcg) + lock-free atomicMin union
__device__ __forceinline__ int32_t uf_find(const int32_t* __restrict__ L, int32_t x) {
    int32_t p = __ldcg(&L[x]) - 1;
    while (p != x) {
        x = p;
        p = __ldcg(&L[x]) - 1;
    }
    return x;
}

__device__ __forceinline__ void uf_union(int32_t* __restrict__ L, int32_t a, int32_t b) {
    bool done = false;
    do {
        a = uf_find(L, a);
        b = uf_find(L, b);
        if (a == b) return;
        if (a < b) {
            int32_t old = atomicMin(&L[b], a + 1) - 1;
            done = (old == b);
            b = old;
        } else {
            int32_t old = atomicMin(&L[a], b + 1) - 1;
            done = (old == a);
            a = old;
        }
    } while (!done);
}

__global__ void ccl3d_init_kernel(
    const uint8_t* __restrict__ mask, int32_t* __restrict__ labels,
    int32_t B, int32_t V) {
    int64_t gid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total = static_cast<int64_t>(B) * V;
    if (gid >= total) return;
    int32_t idx = static_cast<int32_t>(gid % V);
    labels[gid] = mask[gid] ? (idx + 1) : 0;
}

__global__ void ccl3d_merge_kernel(
    const uint8_t* __restrict__ mask, int32_t* __restrict__ labels,
    int32_t B, int32_t D, int32_t H, int32_t W) {
    int32_t V = D * H * W;
    int64_t gid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total = static_cast<int64_t>(B) * V;
    if (gid >= total || mask[gid] == 0) return;

    int32_t b = static_cast<int32_t>(gid / V);
    int32_t idx = static_cast<int32_t>(gid - static_cast<int64_t>(b) * V);
    int32_t HW = H * W;
    int32_t z = idx / HW;
    int32_t rem = idx - z * HW;
    int32_t y = rem / W;
    int32_t x = rem - y * W;

    const uint8_t* m = mask + static_cast<int64_t>(b) * V;
    int32_t* L = labels + static_cast<int64_t>(b) * V;

    // 13 backward neighbors in 26-connectivity
    for (int32_t dz = -1; dz <= 0; ++dz) {
        int32_t nz = z + dz;
        if (nz < 0) continue;
        int32_t dy_max = (dz == 0) ? 0 : 1;
        for (int32_t dy = -1; dy <= dy_max; ++dy) {
            int32_t ny = y + dy;
            if (ny < 0 || ny >= H) continue;
            int32_t dx_max = (dz == 0 && dy == 0) ? -1 : 1;
            for (int32_t dx = -1; dx <= dx_max; ++dx) {
                int32_t nx = x + dx;
                if (nx < 0 || nx >= W) continue;
                int32_t nidx = nz * HW + ny * W + nx;
                if (m[nidx]) {
                    uf_union(L, idx, nidx);
                }
            }
        }
    }
}

__global__ void ccl3d_flatten_kernel(
    int32_t* __restrict__ labels, int32_t B, int32_t V) {
    int64_t gid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total = static_cast<int64_t>(B) * V;
    if (gid >= total) return;
    int32_t val = labels[gid];
    if (val == 0) return;
    int32_t b = static_cast<int32_t>(gid / V);
    int32_t* L = labels + static_cast<int64_t>(b) * V;
    int32_t x = val - 1;
    int32_t p = L[x] - 1;
    while (p != x) {
        x = p;
        p = L[x] - 1;
    }
    labels[gid] = x + 1;
}

extern "C" void launch_ccl3d(
    const uint8_t* mask, int32_t* labels,
    int32_t B, int32_t D, int32_t H, int32_t W, cudaStream_t stream) {
    int32_t V = D * H * W;
    int64_t total = static_cast<int64_t>(B) * V;
    if (total <= 0) return;
    int32_t threads = 256;
    int32_t blocks = static_cast<int32_t>((total + threads - 1) / threads);
    ccl3d_init_kernel<<<blocks, threads, 0, stream>>>(mask, labels, B, V);
    ccl3d_merge_kernel<<<blocks, threads, 0, stream>>>(mask, labels, B, D, H, W);
    ccl3d_flatten_kernel<<<blocks, threads, 0, stream>>>(labels, B, V);
}
