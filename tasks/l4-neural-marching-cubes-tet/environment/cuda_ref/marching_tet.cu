#include <cuda_runtime.h>
#include <torch/extension.h>
#include <cmath>
#include <cstdint>

__device__ __constant__ int8_t c_num_tris[16] = {
    0, 1, 1, 2, 1, 2, 2, 1, 1, 2, 2, 1, 2, 1, 1, 0
};

__device__ __constant__ int8_t c_tri_table[16][6] = {
    {-1, -1, -1, -1, -1, -1},
    { 1,  0,  2, -1, -1, -1},
    { 4,  0,  3, -1, -1, -1},
    { 1,  4,  2,  1,  3,  4},
    { 3,  1,  5, -1, -1, -1},
    { 2,  3,  0,  2,  5,  3},
    { 1,  4,  0,  1,  5,  4},
    { 4,  2,  5, -1, -1, -1},
    { 4,  5,  2, -1, -1, -1},
    { 4,  1,  0,  4,  5,  1},
    { 3,  2,  0,  3,  5,  2},
    { 1,  3,  5, -1, -1, -1},
    { 4,  1,  2,  4,  3,  1},
    { 3,  0,  4, -1, -1, -1},
    { 2,  0,  1, -1, -1, -1},
    {-1, -1, -1, -1, -1, -1}
};

__device__ __constant__ int8_t c_edge_v0[6] = {0, 0, 0, 1, 1, 2};
__device__ __constant__ int8_t c_edge_v1[6] = {1, 2, 3, 2, 3, 3};

__global__ void marching_tetrahedra_kernel(
    const float* __restrict__ verts,
    const float* __restrict__ sdf,
    const int32_t* __restrict__ tets,
    float* __restrict__ tri_verts,
    int32_t* __restrict__ tri_counts,
    int64_t T) {
    int64_t t = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T) return;

    int32_t v[4];
    float s[4];
    v[0] = tets[t * 4 + 0];
    v[1] = tets[t * 4 + 1];
    v[2] = tets[t * 4 + 2];
    v[3] = tets[t * 4 + 3];

    s[0] = sdf[v[0]];
    s[1] = sdf[v[1]];
    s[2] = sdf[v[2]];
    s[3] = sdf[v[3]];

    int code = ((s[0] > 0.0f) ? 1 : 0)
             | ((s[1] > 0.0f) ? 2 : 0)
             | ((s[2] > 0.0f) ? 4 : 0)
             | ((s[3] > 0.0f) ? 8 : 0);

    int ntri = c_num_tris[code];
    tri_counts[t] = ntri;

    float* out = tri_verts + t * 18;
    #pragma unroll
    for (int i = 0; i < 18; ++i) out[i] = 0.0f;
    if (ntri == 0) return;

    int total_corners = ntri * 3;
    for (int c = 0; c < total_corners; ++c) {
        int e = c_tri_table[code][c];
        int a = c_edge_v0[e];
        int b = c_edge_v1[e];
        int32_t va = v[a];
        int32_t vb = v[b];
        float sa = fabsf(s[a]);
        float sb = fabsf(s[b]);
        float inv_denom = 1.0f / fmaxf(sa + sb, 1e-12f);
        float wa = sb * inv_denom;
        float wb = sa * inv_denom;
        out[c * 3 + 0] = wa * verts[va * 3 + 0] + wb * verts[vb * 3 + 0];
        out[c * 3 + 1] = wa * verts[va * 3 + 1] + wb * verts[vb * 3 + 1];
        out[c * 3 + 2] = wa * verts[va * 3 + 2] + wb * verts[vb * 3 + 2];
    }
}

std::pair<torch::Tensor, torch::Tensor> marching_tetrahedra_cuda(
    torch::Tensor verts,
    torch::Tensor sdf,
    torch::Tensor tets) {
    int64_t T = tets.size(0);
    auto tri_verts = torch::empty({T, 2, 3, 3}, verts.options());
    auto tri_counts = torch::empty({T}, tets.options());
    if (T == 0) return {tri_verts, tri_counts};
    int threads = 256;
    int blocks = (int)((T + threads - 1) / threads);
    marching_tetrahedra_kernel<<<blocks, threads>>>(
        verts.data_ptr<float>(),
        sdf.data_ptr<float>(),
        tets.data_ptr<int32_t>(),
        tri_verts.data_ptr<float>(),
        tri_counts.data_ptr<int32_t>(),
        T);
    return {tri_verts, tri_counts};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("marching_tetrahedra_extract", &marching_tetrahedra_cuda, "Marching Tetrahedra CUDA");
}
