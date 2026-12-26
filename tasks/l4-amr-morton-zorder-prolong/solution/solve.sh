#!/usr/bin/env bash
set -euo pipefail
cd /workspace

cat << 'KERNEL_EOF' > csrc/kernel.cpp
#include "kernel_operator.h"
#include <cstdint>

using namespace AscendC;

constexpr int32_t IDX_CAP = 2048;
constexpr int32_t LEAF_CAP = 4096;
constexpr int32_t MAX_C = 64;
constexpr int32_t OUT_FLOATS = 4096;
constexpr int32_t MAX_QTILE = 256;

__aicore__ inline uint64_t split3_21(uint32_t a) {
    uint64_t x = a & 0x1fffffu;
    x = (x | (x << 32)) & 0x1f00000000ffffULL;
    x = (x | (x << 16)) & 0x1f0000ff0000ffULL;
    x = (x | (x << 8))  & 0x100f00f00f00f00fULL;
    x = (x | (x << 4))  & 0x10c30c30c30c30c3ULL;
    x = (x | (x << 2))  & 0x1249249249249249ULL;
    return x;
}

__aicore__ inline int64_t morton3d_encode(int32_t x, int32_t y, int32_t z) {
    return static_cast<int64_t>(split3_21(static_cast<uint32_t>(x)) |
                                (split3_21(static_cast<uint32_t>(y)) << 1) |
                                (split3_21(static_cast<uint32_t>(z)) << 2));
}

__aicore__ inline float minmod_f32(float a, float b) {
    if (a * b > 0.0f) {
        float aa = (a >= 0.0f) ? a : -a;
        float ab = (b >= 0.0f) ? b : -b;
        float m = (aa < ab) ? aa : ab;
        return (a > 0.0f) ? m : -m;
    }
    return 0.0f;
}

class AmrMortonProlongOracle {
public:
    __aicore__ inline void Init(
        GM_ADDR sorted_codes, GM_ADDR coarse_u, GM_ADDR query_coords, GM_ADDR fine_u,
        int32_t N_, int32_t Q_, int32_t C_) {
        N = N_; Q = Q_; C = C_;
        codesGm.SetGlobalBuffer((__gm__ int64_t*)sorted_codes, static_cast<uint32_t>(N));
        coarseGm.SetGlobalBuffer((__gm__ float*)coarse_u, static_cast<uint32_t>(N) * C);
        queryGm.SetGlobalBuffer((__gm__ int32_t*)query_coords, static_cast<uint32_t>(Q) * 3);
        fineGm.SetGlobalBuffer((__gm__ float*)fine_u, static_cast<uint32_t>(Q) * C);

        pipe.InitBuffer(idxBuf, IDX_CAP * sizeof(int64_t));      // 16 KB
        pipe.InitBuffer(leafBuf, LEAF_CAP * sizeof(int64_t));    // 32 KB
        pipe.InitBuffer(qBuf, MAX_QTILE * 3 * sizeof(int32_t));  // 3 KB
        pipe.InitBuffer(uBuf, 7 * MAX_C * sizeof(float));        // 1.75 KB
        pipe.InitBuffer(outBuf, OUT_FLOATS * sizeof(float));     // 16 KB

        stride = (N + IDX_CAP - 1) / IDX_CAP;
        if (stride < 1) stride = 1;
        numIdx = (N + stride - 1) / stride;
        qTile = OUT_FLOATS / C;
        if (qTile > MAX_QTILE) qTile = MAX_QTILE;
        if (qTile < 8) qTile = 8;
        qTile = (qTile / 8) * 8;
        cachedLeafStart = -1;
        cachedLeafLen = 0;
    }

    __aicore__ inline void BuildCoarseIndex(LocalTensor<int64_t>& idxUb, LocalTensor<int64_t>& leafUb) {
        DataCopyPadExtParams<int64_t> padParams{false, 0, 0, 0};
        int32_t nextIdx = 0;
        for (int32_t base = 0; base < N; base += LEAF_CAP) {
            int32_t cnt = N - base;
            if (cnt > LEAF_CAP) cnt = LEAF_CAP;
            DataCopyExtParams cParams{1, static_cast<uint32_t>(cnt * sizeof(int64_t)), 0, 0, 0};
            DataCopyPad(leafUb, codesGm[base], cParams, padParams);
            PipeBarrier<PIPE_ALL>();
            while (nextIdx < numIdx) {
                int32_t pos = nextIdx * stride;
                if (pos >= base + cnt) break;
                idxUb.SetValue(nextIdx, leafUb.GetValue(pos - base));
                ++nextIdx;
            }
        }
        // If N <= LEAF_CAP, leafUb already holds the entire sorted_codes array!
        if (N <= LEAF_CAP) {
            cachedLeafStart = 0;
            cachedLeafLen = N;
        }
    }

    __aicore__ inline int32_t BSearch(
        int64_t key, LocalTensor<int64_t>& idxUb, LocalTensor<int64_t>& leafUb) {
        if (key < idxUb.GetValue(0)) return -1;
        // 1. Binary search coarse index in UB for largest bi with idxUb[bi] <= key
        int32_t lo = 0, hi = numIdx - 1;
        while (lo < hi) {
            int32_t mid = (lo + hi + 1) >> 1;
            if (idxUb.GetValue(mid) <= key) lo = mid;
            else hi = mid - 1;
        }
        int32_t leafStart = lo * stride;
        int32_t leafLen = N - leafStart;
        if (leafLen > stride) leafLen = stride;

        // 2. Check UB leaf cache; DMA load only on miss
        if (!(cachedLeafStart <= leafStart && leafStart + leafLen <= cachedLeafStart + cachedLeafLen)) {
            int32_t loadLen = N - leafStart;
            if (loadLen > LEAF_CAP) loadLen = LEAF_CAP;
            if (loadLen < leafLen) loadLen = leafLen;
            // Align leaf load up to 256 elements (2 KB) to maximize spatial hits for nearby queries
            int32_t wantLen = (leafLen < 256) ? 256 : leafLen;
            if (wantLen > N - leafStart) wantLen = N - leafStart;
            if (wantLen > LEAF_CAP) wantLen = LEAF_CAP;
            DataCopyExtParams lParams{1, static_cast<uint32_t>(wantLen * sizeof(int64_t)), 0, 0, 0};
            DataCopyPadExtParams<int64_t> padParams{false, 0, 0, 0};
            DataCopyPad(leafUb, codesGm[leafStart], lParams, padParams);
            PipeBarrier<PIPE_ALL>();
            cachedLeafStart = leafStart;
            cachedLeafLen = wantLen;
        }

        // 3. Binary search inside UB leaf cache
        int32_t off = leafStart - cachedLeafStart;
        int32_t l = 0, r = leafLen - 1;
        while (l <= r) {
            int32_t m = (l + r) >> 1;
            int64_t v = leafUb.GetValue(off + m);
            if (v == key) return leafStart + m;
            if (v < key) l = m + 1;
            else r = m - 1;
        }
        return -1;
    }

    __aicore__ inline void Process() {
        int32_t coreIdx = GetBlockIdx();
        int32_t coreNum = GetBlockNum();
        int32_t totalTiles = (Q + qTile - 1) / qTile;

        LocalTensor<int64_t> idxUb = idxBuf.Get<int64_t>();
        LocalTensor<int64_t> leafUb = leafBuf.Get<int64_t>();
        LocalTensor<int32_t> qUb = qBuf.Get<int32_t>();
        LocalTensor<float> uUb = uBuf.Get<float>();
        LocalTensor<float> outUb = outBuf.Get<float>();

        BuildCoarseIndex(idxUb, leafUb);

        DataCopyPadExtParams<int32_t> qPad{false, 0, 0, 0};
        DataCopyPadExtParams<float> fPad{false, 0, 0, 0};
        DataCopyExtParams uRowParams{1, static_cast<uint32_t>(C * sizeof(float)), 0, 0, 0};
        constexpr int32_t MAX_COORD = (1 << 21) - 1;

        for (int32_t tid = coreIdx; tid < totalTiles; tid += coreNum) {
            int32_t qStart = tid * qTile;
            int32_t qCnt = Q - qStart;
            if (qCnt > qTile) qCnt = qTile;

            DataCopyExtParams qParams{1, static_cast<uint32_t>(qCnt * 3 * sizeof(int32_t)), 0, 0, 0};
            DataCopyPad(qUb, queryGm[static_cast<int64_t>(qStart) * 3], qParams, qPad);
            PipeBarrier<PIPE_ALL>();

            for (int32_t l = 0; l < qCnt; ++l) {
                int32_t fx = qUb.GetValue(l * 3 + 0);
                int32_t fy = qUb.GetValue(l * 3 + 1);
                int32_t fz = qUb.GetValue(l * 3 + 2);
                int32_t cx = fx >> 1;
                int32_t cy = fy >> 1;
                int32_t cz = fz >> 1;

                int32_t ic = (cx >= 0 && cx <= MAX_COORD && cy >= 0 && cy <= MAX_COORD && cz >= 0 && cz <= MAX_COORD)
                             ? BSearch(morton3d_encode(cx, cy, cz), idxUb, leafUb) : -1;
                int32_t outBase = l * C;
                if (ic < 0) {
                    for (int32_t c = 0; c < C; ++c) outUb.SetValue(outBase + c, 0.0f);
                    continue;
                }

                int32_t nbr[6];
                nbr[0] = (cx > 0)         ? BSearch(morton3d_encode(cx - 1, cy, cz), idxUb, leafUb) : -1;
                nbr[1] = (cx < MAX_COORD) ? BSearch(morton3d_encode(cx + 1, cy, cz), idxUb, leafUb) : -1;
                nbr[2] = (cy > 0)         ? BSearch(morton3d_encode(cx, cy - 1, cz), idxUb, leafUb) : -1;
                nbr[3] = (cy < MAX_COORD) ? BSearch(morton3d_encode(cx, cy + 1, cz), idxUb, leafUb) : -1;
                nbr[4] = (cz > 0)         ? BSearch(morton3d_encode(cx, cy, cz - 1), idxUb, leafUb) : -1;
                nbr[5] = (cz < MAX_COORD) ? BSearch(morton3d_encode(cx, cy, cz + 1), idxUb, leafUb) : -1;

                // Load center and existing neighbors into uUb[slot * MAX_C]
                DataCopyPad(uUb[0], coarseGm[static_cast<int64_t>(ic) * C], uRowParams, fPad);
                for (int32_t k = 0; k < 6; ++k) {
                    if (nbr[k] >= 0) {
                        DataCopyPad(uUb[(k + 1) * MAX_C], coarseGm[static_cast<int64_t>(nbr[k]) * C], uRowParams, fPad);
                    }
                }
                PipeBarrier<PIPE_ALL>();

                int32_t offXm = (nbr[0] >= 0) ? (1 * MAX_C) : 0;
                int32_t offXp = (nbr[1] >= 0) ? (2 * MAX_C) : 0;
                int32_t offYm = (nbr[2] >= 0) ? (3 * MAX_C) : 0;
                int32_t offYp = (nbr[3] >= 0) ? (4 * MAX_C) : 0;
                int32_t offZm = (nbr[4] >= 0) ? (5 * MAX_C) : 0;
                int32_t offZp = (nbr[5] >= 0) ? (6 * MAX_C) : 0;

                float sx = (fx & 1) ? 1.0f : -1.0f;
                float sy = (fy & 1) ? 1.0f : -1.0f;
                float sz = (fz & 1) ? 1.0f : -1.0f;

                for (int32_t c = 0; c < C; ++c) {
                    float uc = uUb.GetValue(c);
                    float gx = minmod_f32(uc - uUb.GetValue(offXm + c), uUb.GetValue(offXp + c) - uc);
                    float gy = minmod_f32(uc - uUb.GetValue(offYm + c), uUb.GetValue(offYp + c) - uc);
                    float gz = minmod_f32(uc - uUb.GetValue(offZm + c), uUb.GetValue(offZp + c) - uc);
                    outUb.SetValue(outBase + c, uc + 0.25f * (sx * gx + sy * gy + sz * gz));
                }
            }

            PipeBarrier<PIPE_ALL>();
            DataCopyExtParams outParams{1, static_cast<uint32_t>(qCnt * C * sizeof(float)), 0, 0, 0};
            DataCopyPad(fineGm[static_cast<int64_t>(qStart) * C], outUb, outParams);
            PipeBarrier<PIPE_ALL>();
        }
    }

private:
    TPipe pipe;
    TBuf<TPosition::VECCALC> idxBuf, leafBuf, qBuf, uBuf, outBuf;
    GlobalTensor<int64_t> codesGm;
    GlobalTensor<float> coarseGm, fineGm;
    GlobalTensor<int32_t> queryGm;
    int32_t N, Q, C, stride, numIdx, qTile, cachedLeafStart, cachedLeafLen;
};

extern "C" __global__ __aicore__ void amr_morton_prolong_kernel(
    GM_ADDR sorted_codes, GM_ADDR coarse_u, GM_ADDR query_coords, GM_ADDR fine_u,
    int32_t N, int32_t Q, int32_t C) {
    AmrMortonProlongOracle op;
    op.Init(sorted_codes, coarse_u, query_coords, fine_u, N, Q, C);
    op.Process();
}

void launch_amr_morton_prolong(
    uint32_t blockDim, void* stream,
    void* sorted_codes, void* coarse_u, void* query_coords, void* fine_u,
    int32_t N, int32_t Q, int32_t C) {
    amr_morton_prolong_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(sorted_codes),
        reinterpret_cast<uint8_t*>(coarse_u),
        reinterpret_cast<uint8_t*>(query_coords),
        reinterpret_cast<uint8_t*>(fine_u),
        N, Q, C);
}
KERNEL_EOF

cat << 'SOL_EOF' > solution.py
import torch
import torch_npu
import c2a_ext

def amr_morton_zorder_prolong(sorted_codes: torch.Tensor, coarse_u: torch.Tensor, query_coords: torch.Tensor) -> torch.Tensor:
    return c2a_ext.amr_morton_zorder_prolong(sorted_codes, coarse_u, query_coords)
SOL_EOF

bash build.sh
python3 dev_bench.py
