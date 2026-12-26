#include <cuda_runtime.h>
#include <cstdint>
#include <cmath>

__device__ __forceinline__ float tri_ndc_depth(
    int tri, const float* __restrict__ pos_clip, const int* __restrict__ tri_idx)
{
    int v0 = tri_idx[tri * 3 + 0];
    int v1 = tri_idx[tri * 3 + 1];
    int v2 = tri_idx[tri * 3 + 2];
    float z0 = pos_clip[v0 * 4 + 2] / pos_clip[v0 * 4 + 3];
    float z1 = pos_clip[v1 * 4 + 2] / pos_clip[v1 * 4 + 3];
    float z2 = pos_clip[v2 * 4 + 2] / pos_clip[v2 * 4 + 3];
    return (z0 + z1 + z2) * (1.0f / 3.0f);
}

__device__ __forceinline__ float eval_pair_alpha(
    int id0, int id1, int x0, int y0, int d,
    int H, int W, int V, int T,
    const float* __restrict__ pos_clip,
    const int* __restrict__ tri_idx)
{
    if (id0 == id1) return 0.0f;
    if (id0 <= 0 && id1 <= 0) return 0.0f;

    int tri = -1;
    float ds = 1.0f;
    if (id0 > 0 && id1 <= 0) {
        tri = id0 - 1;
        ds = 1.0f;
    } else if (id0 <= 0 && id1 > 0) {
        tri = id1 - 1;
        ds = -1.0f;
    } else {
        float zd0 = tri_ndc_depth(id0 - 1, pos_clip, tri_idx);
        float zd1 = tri_ndc_depth(id1 - 1, pos_clip, tri_idx);
        if (zd0 <= zd1) {
            tri = id0 - 1;
            ds = 1.0f;
        } else {
            tri = id1 - 1;
            ds = -1.0f;
        }
    }
    if (tri < 0 || tri >= T) return 0.0f;

    int vi0 = tri_idx[tri * 3 + 0];
    int vi1 = tri_idx[tri * 3 + 1];
    int vi2 = tri_idx[tri * 3 + 2];
    if (vi0 < 0 || vi0 >= V || vi1 < 0 || vi1 >= V || vi2 < 0 || vi2 >= V) return 0.0f;

    int px = (ds > 0.0f) ? x0 : (x0 + (1 - d));
    int py = (ds > 0.0f) ? y0 : (y0 + d);

    float xh = 0.5f * (float)W;
    float yh = 0.5f * (float)H;
    float fx = (float)px + 0.5f - xh;
    float fy = (float)py + 0.5f - yh;

    float w0 = 1.0f / pos_clip[vi0 * 4 + 3];
    float w1 = 1.0f / pos_clip[vi1 * 4 + 3];
    float w2 = 1.0f / pos_clip[vi2 * 4 + 3];

    float vx0 = pos_clip[vi0 * 4 + 0] * w0 * xh - fx;
    float vy0 = pos_clip[vi0 * 4 + 1] * w0 * yh - fy;
    float vx1 = pos_clip[vi1 * 4 + 0] * w1 * xh - fx;
    float vy1 = pos_clip[vi1 * 4 + 1] * w1 * yh - fy;
    float vx2 = pos_clip[vi2 * 4 + 0] * w2 * xh - fx;
    float vy2 = pos_clip[vi2 * 4 + 1] * w2 * yh - fy;

    if (d) {
        float tmp;
        tmp = vx0; vx0 = vy0; vy0 = tmp;
        tmp = vx1; vx1 = vy1; vy1 = tmp;
        tmp = vx2; vx2 = vy2; vy2 = tmp;
    }

    float xs[3] = {vx0, vx1, vx2};
    float ys[3] = {vy0, vy1, vy2};

    float best_d = -1e30f;
    float best_dx = 0.0f;
    float best_dy = 0.0f;
    bool found = false;

    // Edge 0: 1->2, Edge 1: 2->0, Edge 2: 0->1
    const int ea[3] = {1, 2, 0};
    const int eb[3] = {2, 0, 1};
    for (int e = 0; e < 3; ++e) {
        float xa = xs[ea[e]], ya = ys[ea[e]];
        float xb = xs[eb[e]], yb = ys[eb[e]];
        float dx = xb - xa;
        float dy = yb - ya;
        if (ya * yb <= 0.0f && fabsf(dy) > 1e-12f) {
            float de = ds * (xa * dy - ya * dx) / dy;
            if (!found || de > best_d) {
                best_d = de;
                best_dx = dx;
                best_dy = dy;
                found = true;
            }
        }
    }

    if (!found) return 0.0f;
    if (fabsf(best_dy) < fabsf(best_dx)) return 0.0f;
    const float eps = 0.0625f;
    if (best_d > -eps && best_d < 1.0f + eps) {
        float dc = fminf(fmaxf(best_d, 0.0f), 1.0f);
        return ds * (0.5f - dc);
    }
    return 0.0f;
}

__global__ void nvdiffrast_antialias_silhouette_kernel(
    const float* __restrict__ color,
    const int* __restrict__ rast_tri_id,
    const float* __restrict__ pos_clip,
    const int* __restrict__ tri_idx,
    float* __restrict__ out,
    int B, int H, int W, int C, int V, int T)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * H * W;
    if (idx >= total) return;

    int x = idx % W;
    int tmp = idx / W;
    int y = tmp % H;
    int b = tmp / H;

    int base_pix = (b * H + y) * W + x;
    int id_c = rast_tri_id[base_pix];
    int id_r = (x + 1 < W) ? rast_tri_id[base_pix + 1] : id_c;
    int id_l = (x > 0)     ? rast_tri_id[base_pix - 1] : id_c;
    int id_d = (y + 1 < H) ? rast_tri_id[base_pix + W] : id_c;
    int id_u = (y > 0)     ? rast_tri_id[base_pix - W] : id_c;

    const float* c0 = color + base_pix * C;
    float* o0 = out + base_pix * C;

    if (id_c == id_r && id_c == id_l && id_c == id_d && id_c == id_u) {
        for (int c = 0; c < C; ++c) o0[c] = c0[c];
        return;
    }

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int c = 0; c < C; ++c) acc[c] = c0[c];

    if (x + 1 < W && id_c != id_r) {
        float a = eval_pair_alpha(id_c, id_r, x, y, 0, H, W, V, T, pos_clip, tri_idx);
        if (a > 0.0f) {
            const float* cr = color + (base_pix + 1) * C;
            for (int c = 0; c < C; ++c) acc[c] += a * (cr[c] - c0[c]);
        }
    }
    if (x > 0 && id_l != id_c) {
        float a = eval_pair_alpha(id_l, id_c, x - 1, y, 0, H, W, V, T, pos_clip, tri_idx);
        if (a < 0.0f) {
            const float* cl = color + (base_pix - 1) * C;
            for (int c = 0; c < C; ++c) acc[c] += a * (c0[c] - cl[c]);
        }
    }
    if (y + 1 < H && id_c != id_d) {
        float a = eval_pair_alpha(id_c, id_d, x, y, 1, H, W, V, T, pos_clip, tri_idx);
        if (a > 0.0f) {
            const float* cd = color + (base_pix + W) * C;
            for (int c = 0; c < C; ++c) acc[c] += a * (cd[c] - c0[c]);
        }
    }
    if (y > 0 && id_u != id_c) {
        float a = eval_pair_alpha(id_u, id_c, x, y - 1, 1, H, W, V, T, pos_clip, tri_idx);
        if (a < 0.0f) {
            const float* cu = color + (base_pix - W) * C;
            for (int c = 0; c < C; ++c) acc[c] += a * (c0[c] - cu[c]);
        }
    }

    for (int c = 0; c < C; ++c) o0[c] = acc[c];
}

extern "C" void launch_nvdiffrast_antialias_silhouette(
    const float* color, const int* rast_tri_id,
    const float* pos_clip, const int* tri_idx,
    float* out, int B, int H, int W, int C, int V, int T,
    void* stream)
{
    int total = B * H * W;
    int threads = 256;
    int blocks = (total + threads - 1) / threads;
    nvdiffrast_antialias_silhouette_kernel<<<blocks, threads, 0, (cudaStream_t)stream>>>(
        color, rast_tri_id, pos_clip, tri_idx, out, B, H, W, C, V, T);
}
