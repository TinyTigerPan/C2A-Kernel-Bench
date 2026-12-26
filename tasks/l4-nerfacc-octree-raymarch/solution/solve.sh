#!/usr/bin/env bash
set -euo pipefail
cd /workspace

cat << 'KERNEL_EOF' > csrc/kernel.cpp
#include "kernel_operator.h"
#include <cstdint>

using namespace AscendC;

constexpr int32_t TILE_R = 16;
constexpr int32_t OCC_CACHE_BYTES = 65536; // 64 KB: holds entire G=64 grid (32KB) or 1024x64B cache for G=128
constexpr int32_t CACHE_LINE_SHIFT = 6;    // 64 bytes per cache line
constexpr int32_t CACHE_LINE_BYTES = 64;
constexpr int32_t CACHE_NUM_LINES = OCC_CACHE_BYTES / CACHE_LINE_BYTES; // 1024
constexpr int32_t OUT_CHUNK = 1024;

__aicore__ inline float asc_abs(float x) { return x < 0.0f ? -x : x; }
__aicore__ inline float asc_min(float a, float b) { return a < b ? a : b; }
__aicore__ inline float asc_max(float a, float b) { return a > b ? a : b; }
__aicore__ inline int32_t asc_floor_i32(float x) {
    int32_t i = static_cast<int32_t>(x);
    return (static_cast<float>(i) > x) ? (i - 1) : i;
}

class NerfaccRaymarchOracle {
public:
    __aicore__ inline NerfaccRaymarchOracle() {}
    __aicore__ inline void Init(
        GM_ADDR rays_o, GM_ADDR rays_d, GM_ADDR t_min, GM_ADDR t_max,
        GM_ADDR occ_bitfield, GM_ADDR aabb,
        GM_ADDR t_starts, GM_ADDR t_ends, GM_ADDR n_samples,
        int32_t R, int32_t G, float step_size, int32_t max_steps) {
        this->R = R;
        this->G = G;
        this->step_size = step_size;
        this->max_steps = max_steps;
        this->occ_bytes = (G * G * G) >> 3;

        roGm.SetGlobalBuffer((__gm__ float*)rays_o, R * 3);
        rdGm.SetGlobalBuffer((__gm__ float*)rays_d, R * 3);
        tminGm.SetGlobalBuffer((__gm__ float*)t_min, R);
        tmaxGm.SetGlobalBuffer((__gm__ float*)t_max, R);
        occGm.SetGlobalBuffer((__gm__ uint8_t*)occ_bitfield, occ_bytes);
        aabbGm.SetGlobalBuffer((__gm__ float*)aabb, 6);
        tsGm.SetGlobalBuffer((__gm__ float*)t_starts, static_cast<int64_t>(R) * max_steps);
        teGm.SetGlobalBuffer((__gm__ float*)t_ends, static_cast<int64_t>(R) * max_steps);
        nsGm.SetGlobalBuffer((__gm__ int32_t*)n_samples, R);

        pipe.InitBuffer(occBuf, OCC_CACHE_BYTES);
        pipe.InitBuffer(aabbBuf, 32);
        pipe.InitBuffer(roBuf, TILE_R * 3 * sizeof(float) + 32);
        pipe.InitBuffer(rdBuf, TILE_R * 3 * sizeof(float) + 32);
        pipe.InitBuffer(tminBuf, TILE_R * sizeof(float) + 32);
        pipe.InitBuffer(tmaxBuf, TILE_R * sizeof(float) + 32);
        pipe.InitBuffer(nsBuf, TILE_R * sizeof(int32_t) + 32);
        pipe.InitBuffer(tsOutBuf, OUT_CHUNK * sizeof(float));
        pipe.InitBuffer(teOutBuf, OUT_CHUNK * sizeof(float));
    }

    __aicore__ inline uint8_t ReadOccByte(
        LocalTensor<uint8_t>& occLoc, int32_t byte_idx, bool full_resident, int32_t* tags) {
        if (full_resident) {
            return occLoc.GetValue(byte_idx);
        }
        int32_t line = byte_idx >> CACHE_LINE_SHIFT;
        int32_t slot = line & (CACHE_NUM_LINES - 1);
        if (tags[slot] != line) {
            int32_t gm_off = line << CACHE_LINE_SHIFT;
            int32_t ub_off = slot << CACHE_LINE_SHIFT;
            DataCopy(occLoc[ub_off], occGm[gm_off], CACHE_LINE_BYTES);
            PipeBarrier<PIPE_ALL>();
            tags[slot] = line;
        }
        return occLoc.GetValue((slot << CACHE_LINE_SHIFT) + (byte_idx & (CACHE_LINE_BYTES - 1)));
    }

    __aicore__ inline void Process() {
        int32_t coreIdx = GetBlockIdx();
        int32_t coreNum = GetBlockNum();

        LocalTensor<uint8_t> occLoc = occBuf.Get<uint8_t>();
        LocalTensor<float> aabbLoc = aabbBuf.Get<float>();
        LocalTensor<float> roLoc = roBuf.Get<float>();
        LocalTensor<float> rdLoc = rdBuf.Get<float>();
        LocalTensor<float> tminLoc = tminBuf.Get<float>();
        LocalTensor<float> tmaxLoc = tmaxBuf.Get<float>();
        LocalTensor<int32_t> nsLoc = nsBuf.Get<int32_t>();
        LocalTensor<float> tsOut = tsOutBuf.Get<float>();
        LocalTensor<float> teOut = teOutBuf.Get<float>();

        DataCopyExtParams aabbCp{1, 24, 0, 0, 0};
        DataCopyPadExtParams<float> fPad{false, 0, 0, 0.0f};
        DataCopyPad(aabbLoc, aabbGm[0], aabbCp, fPad);

        bool full_resident = (occ_bytes <= OCC_CACHE_BYTES);
        int32_t tags[CACHE_NUM_LINES];
        if (full_resident) {
            DataCopy(occLoc, occGm[0], occ_bytes);
        } else {
            for (int32_t i = 0; i < CACHE_NUM_LINES; ++i) tags[i] = -1;
        }
        PipeBarrier<PIPE_ALL>();

        float xmin = aabbLoc.GetValue(0), ymin = aabbLoc.GetValue(1), zmin = aabbLoc.GetValue(2);
        float xmax = aabbLoc.GetValue(3), ymax = aabbLoc.GetValue(4), zmax = aabbLoc.GetValue(5);
        float vx = (xmax - xmin) / static_cast<float>(G);
        float vy = (ymax - ymin) / static_cast<float>(G);
        float vz = (zmax - zmin) / static_cast<float>(G);
        float inv_vx = static_cast<float>(G) / (xmax - xmin);
        float inv_vy = static_cast<float>(G) / (ymax - ymin);
        float inv_vz = static_cast<float>(G) / (zmax - zmin);

        for (int32_t r0 = coreIdx * TILE_R; r0 < R; r0 += coreNum * TILE_R) {
            int32_t curR = (r0 + TILE_R <= R) ? TILE_R : (R - r0);
            DataCopyExtParams r3Cp{1, static_cast<uint32_t>(curR * 3 * sizeof(float)), 0, 0, 0};
            DataCopyExtParams r1Cp{1, static_cast<uint32_t>(curR * sizeof(float)), 0, 0, 0};
            DataCopyPad(roLoc, roGm[r0 * 3], r3Cp, fPad);
            DataCopyPad(rdLoc, rdGm[r0 * 3], r3Cp, fPad);
            DataCopyPad(tminLoc, tminGm[r0], r1Cp, fPad);
            DataCopyPad(tmaxLoc, tmaxGm[r0], r1Cp, fPad);
            PipeBarrier<PIPE_ALL>();

            for (int32_t i = 0; i < curR; ++i) {
                float ox = roLoc.GetValue(i * 3 + 0);
                float oy = roLoc.GetValue(i * 3 + 1);
                float oz = roLoc.GetValue(i * 3 + 2);
                float dx = rdLoc.GetValue(i * 3 + 0);
                float dy = rdLoc.GetValue(i * 3 + 1);
                float dz = rdLoc.GetValue(i * 3 + 2);

                float inv_dx = (asc_abs(dx) > 1e-8f) ? (1.0f / dx) : (dx >= 0.0f ? 1e8f : -1e8f);
                float inv_dy = (asc_abs(dy) > 1e-8f) ? (1.0f / dy) : (dy >= 0.0f ? 1e8f : -1e8f);
                float inv_dz = (asc_abs(dz) > 1e-8f) ? (1.0f / dz) : (dz >= 0.0f ? 1e8f : -1e8f);

                float tx0 = (xmin - ox) * inv_dx;
                float tx1 = (xmax - ox) * inv_dx;
                float ty0 = (ymin - oy) * inv_dy;
                float ty1 = (ymax - oy) * inv_dy;
                float tz0 = (zmin - oz) * inv_dz;
                float tz1 = (zmax - oz) * inv_dz;

                float t_enter = asc_max(tminLoc.GetValue(i), asc_max(asc_min(tx0, tx1), asc_max(asc_min(ty0, ty1), asc_min(tz0, tz1))));
                float t_exit  = asc_min(tmaxLoc.GetValue(i), asc_min(asc_max(tx0, tx1), asc_min(asc_max(ty0, ty1), asc_max(tz0, tz1))));

                int32_t cnt = 0;
                int32_t flushed = 0;
                int64_t out_base = static_cast<int64_t>(r0 + i) * max_steps;

                if (t_enter < t_exit && step_size > 0.0f && max_steps > 0) {
                    int32_t k = 0;
                    while (cnt < max_steps) {
                        float t0 = t_enter + static_cast<float>(k) * step_size;
                        if (t0 >= t_exit) break;
                        float t1 = asc_min(t0 + step_size, t_exit);
                        float tm = 0.5f * (t0 + t1);

                        int32_t ix = asc_floor_i32((ox + tm * dx - xmin) * inv_vx);
                        int32_t iy = asc_floor_i32((oy + tm * dy - ymin) * inv_vy);
                        int32_t iz = asc_floor_i32((oz + tm * dz - zmin) * inv_vz);
                        if (ix < 0) ix = 0; else if (ix >= G) ix = G - 1;
                        if (iy < 0) iy = 0; else if (iy >= G) iy = G - 1;
                        if (iz < 0) iz = 0; else if (iz >= G) iz = G - 1;

                        int32_t vid = (ix * G + iy) * G + iz;
                        uint8_t bval = ReadOccByte(occLoc, vid >> 3, full_resident, tags);
                        if ((bval >> (vid & 7)) & 1u) {
                            tsOut.SetValue(cnt - flushed, t0);
                            teOut.SetValue(cnt - flushed, t1);
                            cnt++;
                            k++;
                            if (cnt - flushed == OUT_CHUNK) {
                                PipeBarrier<PIPE_ALL>();
                                DataCopyExtParams oCp{1, static_cast<uint32_t>(OUT_CHUNK * sizeof(float)), 0, 0, 0};
                                DataCopyPad(tsGm[out_base + flushed], tsOut, oCp);
                                DataCopyPad(teGm[out_base + flushed], teOut, oCp);
                                PipeBarrier<PIPE_ALL>();
                                flushed += OUT_CHUNK;
                            }
                        } else {
                            float bx = xmin + static_cast<float>(dx >= 0.0f ? (ix + 1) : ix) * vx;
                            float by = ymin + static_cast<float>(dy >= 0.0f ? (iy + 1) : iy) * vy;
                            float bz = zmin + static_cast<float>(dz >= 0.0f ? (iz + 1) : iz) * vz;
                            float txn = (asc_abs(dx) > 1e-8f) ? (bx - ox) * inv_dx : 1e30f;
                            float tyn = (asc_abs(dy) > 1e-8f) ? (by - oy) * inv_dy : 1e30f;
                            float tzn = (asc_abs(dz) > 1e-8f) ? (bz - oz) * inv_dz : 1e30f;
                            float t_cell_exit = asc_min(txn, asc_min(tyn, tzn));
                            int32_t k_next = asc_floor_i32((t_cell_exit - t_enter - 1e-4f) / step_size - 0.5f);
                            k = (k_next > k) ? k_next : (k + 1);
                        }
                    }
                }

                // Zero remaining slots and flush
                int32_t cur = cnt;
                while (cur < max_steps) {
                    int32_t chunk_end = flushed + OUT_CHUNK;
                    if (chunk_end > max_steps) chunk_end = max_steps;
                    for (int32_t j = cur; j < chunk_end; ++j) {
                        tsOut.SetValue(j - flushed, 0.0f);
                        teOut.SetValue(j - flushed, 0.0f);
                    }
                    PipeBarrier<PIPE_ALL>();
                    int32_t nwrite = chunk_end - flushed;
                    DataCopyExtParams oCp{1, static_cast<uint32_t>(nwrite * sizeof(float)), 0, 0, 0};
                    DataCopyPad(tsGm[out_base + flushed], tsOut, oCp);
                    DataCopyPad(teGm[out_base + flushed], teOut, oCp);
                    PipeBarrier<PIPE_ALL>();
                    flushed = chunk_end;
                    cur = chunk_end;
                }
                if (flushed < max_steps) {
                    PipeBarrier<PIPE_ALL>();
                    int32_t nwrite = max_steps - flushed;
                    DataCopyExtParams oCp{1, static_cast<uint32_t>(nwrite * sizeof(float)), 0, 0, 0};
                    DataCopyPad(tsGm[out_base + flushed], tsOut, oCp);
                    DataCopyPad(teGm[out_base + flushed], teOut, oCp);
                    PipeBarrier<PIPE_ALL>();
                }
                nsLoc.SetValue(i, cnt);
            }
            PipeBarrier<PIPE_ALL>();
            DataCopyExtParams nsCp{1, static_cast<uint32_t>(curR * sizeof(int32_t)), 0, 0, 0};
            DataCopyPad(nsGm[r0], nsLoc, nsCp);
            PipeBarrier<PIPE_ALL>();
        }
    }

private:
    TPipe pipe;
    TBuf<QuePosition::VECCALC> occBuf, aabbBuf, roBuf, rdBuf, tminBuf, tmaxBuf, nsBuf, tsOutBuf, teOutBuf;
    GlobalTensor<float> roGm, rdGm, tminGm, tmaxGm, aabbGm, tsGm, teGm;
    GlobalTensor<uint8_t> occGm;
    GlobalTensor<int32_t> nsGm;
    int32_t R, G, max_steps, occ_bytes;
    float step_size;
};

extern "C" __global__ __aicore__ void nerfacc_octree_raymarch_kernel(
    GM_ADDR rays_o, GM_ADDR rays_d, GM_ADDR t_min, GM_ADDR t_max,
    GM_ADDR occ_bitfield, GM_ADDR aabb,
    GM_ADDR t_starts, GM_ADDR t_ends, GM_ADDR n_samples,
    int32_t R, int32_t G, float step_size, int32_t max_steps) {
    NerfaccRaymarchOracle op;
    op.Init(rays_o, rays_d, t_min, t_max, occ_bitfield, aabb, t_starts, t_ends, n_samples, R, G, step_size, max_steps);
    op.Process();
}

void launch_nerfacc_octree_raymarch(
    uint32_t blockDim, void* stream,
    void* rays_o, void* rays_d, void* t_min, void* t_max,
    void* occ_bitfield, void* aabb,
    void* t_starts, void* t_ends, void* n_samples,
    int32_t R, int32_t G, float step_size, int32_t max_steps) {
    nerfacc_octree_raymarch_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(rays_o), reinterpret_cast<uint8_t*>(rays_d),
        reinterpret_cast<uint8_t*>(t_min), reinterpret_cast<uint8_t*>(t_max),
        reinterpret_cast<uint8_t*>(occ_bitfield), reinterpret_cast<uint8_t*>(aabb),
        reinterpret_cast<uint8_t*>(t_starts), reinterpret_cast<uint8_t*>(t_ends),
        reinterpret_cast<uint8_t*>(n_samples),
        R, G, step_size, max_steps);
}
KERNEL_EOF

cat << 'SOL_EOF' > solution.py
import torch
import torch_npu
import c2a_ext

def nerfacc_octree_raymarch(
    rays_o: torch.Tensor,
    rays_d: torch.Tensor,
    t_min: torch.Tensor,
    t_max: torch.Tensor,
    occ_bitfield: torch.Tensor,
    aabb: torch.Tensor,
    step_size: float,
    max_steps: int,
):
    return c2a_ext.nerfacc_octree_raymarch(
        rays_o.contiguous(),
        rays_d.contiguous(),
        t_min.contiguous(),
        t_max.contiguous(),
        occ_bitfield.contiguous(),
        aabb.contiguous(),
        float(step_size),
        int(max_steps),
    )
SOL_EOF

bash build.sh
