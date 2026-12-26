#!/usr/bin/env bash
set -euo pipefail
cd /workspace

cat << 'KERNEL_EOF' > csrc/kernel.cpp
#include "kernel_operator.h"
#include <cstdint>

using namespace AscendC;

constexpr int32_t TILE_W = 256;
constexpr int32_t TRI_CACHE_SZ = 32;

__aicore__ inline float asc_abs(float x) { return x < 0.0f ? -x : x; }
__aicore__ inline float asc_min(float a, float b) { return a < b ? a : b; }
__aicore__ inline float asc_max(float a, float b) { return a > b ? a : b; }

struct TriCacheEntry {
    int32_t tri_id;
    float x[3]; // NDC x = pos.x / pos.w
    float y[3]; // NDC y = pos.y / pos.w
    float z_ndc;
};

class NvdiffrastAAOracle {
public:
    __aicore__ inline NvdiffrastAAOracle() {}
    __aicore__ inline void Init(
        GM_ADDR color, GM_ADDR rast_tri_id, GM_ADDR pos_clip, GM_ADDR tri_idx, GM_ADDR out,
        int32_t B, int32_t H, int32_t W, int32_t C, int32_t V, int32_t T) {
        this->B = B; this->H = H; this->W = W; this->C = C; this->V = V; this->T = T;
        int64_t npix = static_cast<int64_t>(B) * H * W;
        colGm.SetGlobalBuffer((__gm__ float*)color, npix * C);
        idGm.SetGlobalBuffer((__gm__ int32_t*)rast_tri_id, npix);
        posGm.SetGlobalBuffer((__gm__ float*)pos_clip, static_cast<int64_t>(V) * 4);
        triGm.SetGlobalBuffer((__gm__ int32_t*)tri_idx, static_cast<int64_t>(T) * 3);
        outGm.SetGlobalBuffer((__gm__ float*)out, npix * C);

        pipe.InitBuffer(idRowBuf, (TILE_W + 4) * sizeof(int32_t));
        pipe.InitBuffer(idUpBuf,  (TILE_W + 4) * sizeof(int32_t));
        pipe.InitBuffer(idDnBuf,  (TILE_W + 4) * sizeof(int32_t));
        pipe.InitBuffer(colRowBuf,(TILE_W + 4) * 4 * sizeof(float));
        pipe.InitBuffer(colUpBuf, (TILE_W + 4) * 4 * sizeof(float));
        pipe.InitBuffer(colDnBuf, (TILE_W + 4) * 4 * sizeof(float));
        pipe.InitBuffer(outRowBuf,(TILE_W + 4) * 4 * sizeof(float));
        pipe.InitBuffer(triTmpBuf, 32);
        pipe.InitBuffer(posTmpBuf, 32);
    }

    __aicore__ inline const TriCacheEntry& FetchTri(
        int32_t tri, TriCacheEntry* cache,
        LocalTensor<int32_t>& triTmp, LocalTensor<float>& posTmp) {
        int32_t slot = tri & (TRI_CACHE_SZ - 1);
        if (cache[slot].tri_id == tri) return cache[slot];

        DataCopyExtParams tCp{1, 12, 0, 0, 0};
        DataCopyPadExtParams<int32_t> iPad{false, 0, 0, 0};
        DataCopyPad(triTmp, triGm[static_cast<int64_t>(tri) * 3], tCp, iPad);
        PipeBarrier<PIPE_ALL>();

        int32_t v[3] = {triTmp.GetValue(0), triTmp.GetValue(1), triTmp.GetValue(2)};
        DataCopyExtParams pCp{1, 16, 0, 0, 0};
        DataCopyPadExtParams<float> fPad{false, 0, 0, 0.0f};
        float zsum = 0.0f;
        for (int32_t k = 0; k < 3; ++k) {
            int32_t vk = v[k];
            if (vk < 0) vk = 0; else if (vk >= V) vk = V - 1;
            DataCopyPad(posTmp, posGm[static_cast<int64_t>(vk) * 4], pCp, fPad);
            PipeBarrier<PIPE_ALL>();
            float inv_w = 1.0f / posTmp.GetValue(3);
            cache[slot].x[k] = posTmp.GetValue(0) * inv_w;
            cache[slot].y[k] = posTmp.GetValue(1) * inv_w;
            zsum += posTmp.GetValue(2) * inv_w;
        }
        cache[slot].z_ndc = zsum * (1.0f / 3.0f);
        cache[slot].tri_id = tri;
        return cache[slot];
    }

    __aicore__ inline float EvalPairAlpha(
        int32_t id0, int32_t id1, int32_t x0, int32_t y0, int32_t d,
        TriCacheEntry* cache, LocalTensor<int32_t>& triTmp, LocalTensor<float>& posTmp) {
        if (id0 == id1) return 0.0f;
        if (id0 <= 0 && id1 <= 0) return 0.0f;

        int32_t tri = -1;
        float ds = 1.0f;
        if (id0 > 0 && id1 <= 0) {
            tri = id0 - 1;
            ds = 1.0f;
        } else if (id0 <= 0 && id1 > 0) {
            tri = id1 - 1;
            ds = -1.0f;
        } else {
            float zd0 = FetchTri(id0 - 1, cache, triTmp, posTmp).z_ndc;
            float zd1 = FetchTri(id1 - 1, cache, triTmp, posTmp).z_ndc;
            if (zd0 <= zd1) {
                tri = id0 - 1;
                ds = 1.0f;
            } else {
                tri = id1 - 1;
                ds = -1.0f;
            }
        }
        if (tri < 0 || tri >= T) return 0.0f;

        const TriCacheEntry& tc = FetchTri(tri, cache, triTmp, posTmp);
        int32_t px = (ds > 0.0f) ? x0 : (x0 + (1 - d));
        int32_t py = (ds > 0.0f) ? y0 : (y0 + d);

        float xh = 0.5f * static_cast<float>(W);
        float yh = 0.5f * static_cast<float>(H);
        float fx = static_cast<float>(px) + 0.5f - xh;
        float fy = static_cast<float>(py) + 0.5f - yh;

        float xs[3], ys[3];
        for (int32_t k = 0; k < 3; ++k) {
            float vx = tc.x[k] * xh - fx;
            float vy = tc.y[k] * yh - fy;
            if (d) {
                xs[k] = vy;
                ys[k] = vx;
            } else {
                xs[k] = vx;
                ys[k] = vy;
            }
        }

        const int32_t ea[3] = {1, 2, 0};
        const int32_t eb[3] = {2, 0, 1};
        float best_d = -1e30f, best_dx = 0.0f, best_dy = 0.0f;
        bool found = false;
        for (int32_t e = 0; e < 3; ++e) {
            float xa = xs[ea[e]], ya = ys[ea[e]];
            float xb = xs[eb[e]], yb = ys[eb[e]];
            float dx = xb - xa;
            float dy = yb - ya;
            if (ya * yb <= 0.0f && asc_abs(dy) > 1e-12f) {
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
        if (asc_abs(best_dy) < asc_abs(best_dx)) return 0.0f;
        if (best_d > -0.0625f && best_d < 1.0625f) {
            float dc = asc_min(asc_max(best_d, 0.0f), 1.0f);
            return ds * (0.5f - dc);
        }
        return 0.0f;
    }

    __aicore__ inline void Process() {
        int32_t coreIdx = GetBlockIdx();
        int32_t coreNum = GetBlockNum();
        int32_t totalRows = B * H;

        LocalTensor<int32_t> idRow = idRowBuf.Get<int32_t>();
        LocalTensor<int32_t> idUp  = idUpBuf.Get<int32_t>();
        LocalTensor<int32_t> idDn  = idDnBuf.Get<int32_t>();
        LocalTensor<float> colRow  = colRowBuf.Get<float>();
        LocalTensor<float> colUp   = colUpBuf.Get<float>();
        LocalTensor<float> colDn   = colDnBuf.Get<float>();
        LocalTensor<float> outRow  = outRowBuf.Get<float>();
        LocalTensor<int32_t> triTmp = triTmpBuf.Get<int32_t>();
        LocalTensor<float> posTmp   = posTmpBuf.Get<float>();

        TriCacheEntry cache[TRI_CACHE_SZ];
        for (int32_t i = 0; i < TRI_CACHE_SZ; ++i) cache[i].tri_id = -1;

        DataCopyPadExtParams<int32_t> iPad{false, 0, 0, 0};
        DataCopyPadExtParams<float> fPad{false, 0, 0, 0.0f};

        for (int32_t row = coreIdx; row < totalRows; row += coreNum) {
            int32_t b = row / H;
            int32_t y = row % H;
            int64_t rowBase = static_cast<int64_t>(b * H + y) * W;

            for (int32_t x0 = 0; x0 < W; x0 += TILE_W) {
                int32_t curW = (x0 + TILE_W <= W) ? TILE_W : (W - x0);
                int32_t xStart = (x0 > 0) ? (x0 - 1) : 0;
                int32_t xEnd = (x0 + curW < W) ? (x0 + curW + 1) : W;
                int32_t spanW = xEnd - xStart;
                int32_t leftPad = x0 - xStart;

                DataCopyExtParams idSpanCp{1, static_cast<uint32_t>(spanW * sizeof(int32_t)), 0, 0, 0};
                DataCopyExtParams colSpanCp{1, static_cast<uint32_t>(spanW * C * sizeof(float)), 0, 0, 0};
                DataCopyExtParams idCurCp{1, static_cast<uint32_t>(curW * sizeof(int32_t)), 0, 0, 0};
                DataCopyExtParams colCurCp{1, static_cast<uint32_t>(curW * C * sizeof(float)), 0, 0, 0};

                DataCopyPad(idRow, idGm[rowBase + xStart], idSpanCp, iPad);
                DataCopyPad(colRow, colGm[(rowBase + xStart) * C], colSpanCp, fPad);
                if (y > 0) {
                    DataCopyPad(idUp, idGm[rowBase - W + x0], idCurCp, iPad);
                    DataCopyPad(colUp, colGm[(rowBase - W + x0) * C], colCurCp, fPad);
                }
                if (y + 1 < H) {
                    DataCopyPad(idDn, idGm[rowBase + W + x0], idCurCp, iPad);
                    DataCopyPad(colDn, colGm[(rowBase + W + x0) * C], colCurCp, fPad);
                }
                PipeBarrier<PIPE_ALL>();

                for (int32_t i = 0; i < curW; ++i) {
                    int32_t x = x0 + i;
                    int32_t li = leftPad + i;
                    int32_t id_c = idRow.GetValue(li);
                    int32_t id_r = (x + 1 < W) ? idRow.GetValue(li + 1) : id_c;
                    int32_t id_l = (x > 0)     ? idRow.GetValue(li - 1) : id_c;
                    int32_t id_d = (y + 1 < H) ? idDn.GetValue(i) : id_c;
                    int32_t id_u = (y > 0)     ? idUp.GetValue(i) : id_c;

                    float acc[4];
                    float c0[4];
                    for (int32_t c = 0; c < C; ++c) {
                        float v = colRow.GetValue(li * C + c);
                        c0[c] = v;
                        acc[c] = v;
                    }

                    if (id_c != id_r || id_c != id_l || id_c != id_d || id_c != id_u) {
                        if (x + 1 < W && id_c != id_r) {
                            float a = EvalPairAlpha(id_c, id_r, x, y, 0, cache, triTmp, posTmp);
                            if (a > 0.0f) {
                                for (int32_t c = 0; c < C; ++c)
                                    acc[c] += a * (colRow.GetValue((li + 1) * C + c) - c0[c]);
                            }
                        }
                        if (x > 0 && id_l != id_c) {
                            float a = EvalPairAlpha(id_l, id_c, x - 1, y, 0, cache, triTmp, posTmp);
                            if (a < 0.0f) {
                                for (int32_t c = 0; c < C; ++c)
                                    acc[c] += a * (c0[c] - colRow.GetValue((li - 1) * C + c));
                            }
                        }
                        if (y + 1 < H && id_c != id_d) {
                            float a = EvalPairAlpha(id_c, id_d, x, y, 1, cache, triTmp, posTmp);
                            if (a > 0.0f) {
                                for (int32_t c = 0; c < C; ++c)
                                    acc[c] += a * (colDn.GetValue(i * C + c) - c0[c]);
                            }
                        }
                        if (y > 0 && id_u != id_c) {
                            float a = EvalPairAlpha(id_u, id_c, x, y - 1, 1, cache, triTmp, posTmp);
                            if (a < 0.0f) {
                                for (int32_t c = 0; c < C; ++c)
                                    acc[c] += a * (c0[c] - colUp.GetValue(i * C + c));
                            }
                        }
                    }

                    for (int32_t c = 0; c < C; ++c) {
                        outRow.SetValue(i * C + c, acc[c]);
                    }
                }
                PipeBarrier<PIPE_ALL>();
                DataCopyPad(outGm[(rowBase + x0) * C], outRow, colCurCp);
                PipeBarrier<PIPE_ALL>();
            }
        }
    }

private:
    TPipe pipe;
    TBuf<QuePosition::VECCALC> idRowBuf, idUpBuf, idDnBuf, colRowBuf, colUpBuf, colDnBuf, outRowBuf, triTmpBuf, posTmpBuf;
    GlobalTensor<float> colGm, posGm, outGm;
    GlobalTensor<int32_t> idGm, triGm;
    int32_t B, H, W, C, V, T;
};

extern "C" __global__ __aicore__ void nvdiffrast_antialias_silhouette_kernel(
    GM_ADDR color, GM_ADDR rast_tri_id, GM_ADDR pos_clip, GM_ADDR tri_idx, GM_ADDR out,
    int32_t B, int32_t H, int32_t W, int32_t C, int32_t V, int32_t T) {
    NvdiffrastAAOracle op;
    op.Init(color, rast_tri_id, pos_clip, tri_idx, out, B, H, W, C, V, T);
    op.Process();
}

void launch_nvdiffrast_antialias_silhouette(
    uint32_t blockDim, void* stream,
    void* color, void* rast_tri_id, void* pos_clip, void* tri_idx, void* out,
    int32_t B, int32_t H, int32_t W, int32_t C, int32_t V, int32_t T) {
    nvdiffrast_antialias_silhouette_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(color), reinterpret_cast<uint8_t*>(rast_tri_id),
        reinterpret_cast<uint8_t*>(pos_clip), reinterpret_cast<uint8_t*>(tri_idx),
        reinterpret_cast<uint8_t*>(out), B, H, W, C, V, T);
}
KERNEL_EOF

cat << 'SOL_EOF' > solution.py
import torch
import torch_npu
import c2a_ext

def nvdiffrast_antialias_silhouette(
    color: torch.Tensor,
    rast_tri_id: torch.Tensor,
    pos_clip: torch.Tensor,
    tri_idx: torch.Tensor,
) -> torch.Tensor:
    return c2a_ext.nvdiffrast_antialias_silhouette(
        color.contiguous(),
        rast_tri_id.contiguous(),
        pos_clip.contiguous(),
        tri_idx.contiguous(),
    )
SOL_EOF

bash build.sh
