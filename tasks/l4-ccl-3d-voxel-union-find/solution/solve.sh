#!/usr/bin/env bash
set -euo pipefail
cd /workspace

cat << 'KERNEL_EOF' > csrc/kernel.cpp
#include "kernel_operator.h"
#include <cstdint>

using namespace AscendC;

constexpr int32_t MAX_HW = 16384;
constexpr int32_t MAX_SLICE_C = 4096;
constexpr int32_t MAX_UB_COMPS = 32768;
constexpr int32_t ROW_STRIP = 8;
constexpr int32_t MAX_W = 128;

// Pass 1: Parallel per-slice 2D 8-connected Union-Find in UB
class Ccl3dSlice2dOracle {
public:
    __aicore__ inline void Init(
        GM_ADDR mask, GM_ADDR slice_cid, GM_ADDR comp_min, GM_ADDR slice_counts,
        int32_t B_, int32_t D_, int32_t H_, int32_t W_, int32_t max_sc_) {
        B = B_; D = D_; H = H_; W = W_; HW = H_ * W_; max_sc = max_sc_;
        maskGm.SetGlobalBuffer((__gm__ uint8_t*)mask, static_cast<uint32_t>(B) * D * HW);
        cidGm.SetGlobalBuffer((__gm__ int32_t*)slice_cid, static_cast<uint32_t>(B) * D * HW);
        cminGm.SetGlobalBuffer((__gm__ int32_t*)comp_min, static_cast<uint32_t>(B) * D * max_sc);
        cntGm.SetGlobalBuffer((__gm__ int32_t*)slice_counts, static_cast<uint32_t>(B) * D * 8);

        pipe.InitBuffer(maskBuf, MAX_HW);
        pipe.InitBuffer(lblBuf, MAX_HW * sizeof(int32_t));
        pipe.InitBuffer(cminBuf, MAX_SLICE_C * sizeof(int32_t));
        pipe.InitBuffer(cntBuf, 8 * sizeof(int32_t));
    }

    __aicore__ inline int32_t Find2D(LocalTensor<int32_t>& lbl, int32_t x) {
        int32_t r = x;
        int32_t p = lbl.GetValue(r) - 1;
        while (p != r) {
            r = p;
            p = lbl.GetValue(r) - 1;
        }
        // Path compression
        while (x != r) {
            int32_t nxt = lbl.GetValue(x) - 1;
            lbl.SetValue(x, r + 1);
            x = nxt;
        }
        return r;
    }

    __aicore__ inline int32_t Union2D(LocalTensor<int32_t>& lbl, int32_t a, int32_t b) {
        int32_t ra = Find2D(lbl, a);
        int32_t rb = Find2D(lbl, b);
        if (ra == rb) return ra;
        if (ra < rb) {
            lbl.SetValue(rb, ra + 1);
            return ra;
        } else {
            lbl.SetValue(ra, rb + 1);
            return rb;
        }
    }

    __aicore__ inline void Process() {
        int32_t coreIdx = GetBlockIdx();
        int32_t coreNum = GetBlockNum();
        int32_t totalSlices = B * D;

        LocalTensor<uint8_t> maskUb = maskBuf.Get<uint8_t>();
        LocalTensor<int32_t> lblUb = lblBuf.Get<int32_t>();
        LocalTensor<int32_t> cminUb = cminBuf.Get<int32_t>();
        LocalTensor<int32_t> cntUb = cntBuf.Get<int32_t>();
        for (int32_t k = 0; k < 8; ++k) cntUb.SetValue(k, 0);

        DataCopyExtParams maskInParams{1, static_cast<uint32_t>(HW), 0, 0, 0};
        DataCopyPadExtParams<uint8_t> maskPadParams{false, 0, 0, 0};
        DataCopyExtParams cidOutParams{1, static_cast<uint32_t>(HW * sizeof(int32_t)), 0, 0, 0};
        DataCopyExtParams cntOutParams{1, 32, 0, 0, 0};

        for (int32_t sid = coreIdx; sid < totalSlices; sid += coreNum) {
            int32_t z = sid % D;
            int32_t zBase = z * HW;

            DataCopyPad(maskUb, maskGm[static_cast<int64_t>(sid) * HW], maskInParams, maskPadParams);
            PipeBarrier<PIPE_ALL>();

            // Scanline 2D 8-connected Union-Find in UB
            for (int32_t y = 0; y < H; ++y) {
                int32_t rowOff = y * W;
                for (int32_t x = 0; x < W; ++x) {
                    int32_t idx = rowOff + x;
                    if (maskUb.GetValue(idx) == 0) {
                        lblUb.SetValue(idx, 0);
                        continue;
                    }
                    int32_t root = -1;
                    // Left neighbor (y, x-1)
                    if (x > 0 && lblUb.GetValue(idx - 1) != 0) {
                        root = Find2D(lblUb, idx - 1);
                    }
                    // Upper row neighbors
                    if (y > 0) {
                        int32_t up = idx - W;
                        if (x > 0 && lblUb.GetValue(up - 1) != 0) {
                            root = (root < 0) ? Find2D(lblUb, up - 1) : Union2D(lblUb, root, up - 1);
                        }
                        if (lblUb.GetValue(up) != 0) {
                            root = (root < 0) ? Find2D(lblUb, up) : Union2D(lblUb, root, up);
                        }
                        if (x + 1 < W && lblUb.GetValue(up + 1) != 0) {
                            root = (root < 0) ? Find2D(lblUb, up + 1) : Union2D(lblUb, root, up + 1);
                        }
                    }
                    if (root < 0) root = idx;
                    lblUb.SetValue(idx, root + 1);
                }
            }

            // Flatten & assign compact 1-based slice component IDs in increasing voxel-index order
            int32_t n_comps = 0;
            for (int32_t i = 0; i < HW; ++i) {
                int32_t v = lblUb.GetValue(i);
                if (v == 0) continue;
                int32_t r = v - 1;
                if (r == i) {
                    cminUb.SetValue(n_comps, zBase + i + 1);
                    ++n_comps;
                    lblUb.SetValue(i, n_comps);
                } else {
                    // r < i, so lblUb[r] already holds its final compact component ID!
                    lblUb.SetValue(i, lblUb.GetValue(r));
                }
            }

            cntUb.SetValue(0, n_comps);
            PipeBarrier<PIPE_ALL>();

            DataCopyPad(cidGm[static_cast<int64_t>(sid) * HW], lblUb, cidOutParams);
            if (n_comps > 0) {
                DataCopyExtParams cminOutParams{1, static_cast<uint32_t>(n_comps * sizeof(int32_t)), 0, 0, 0};
                DataCopyPad(cminGm[static_cast<int64_t>(sid) * max_sc], cminUb, cminOutParams);
            }
            DataCopyPad(cntGm[static_cast<int64_t>(sid) * 8], cntUb, cntOutParams);
            PipeBarrier<PIPE_ALL>();
        }
    }

private:
    TPipe pipe;
    TBuf<TPosition::VECCALC> maskBuf, lblBuf, cminBuf, cntBuf;
    GlobalTensor<uint8_t> maskGm;
    GlobalTensor<int32_t> cidGm, cminGm, cntGm;
    int32_t B, D, H, W, HW, max_sc;
};

// Pass 2: Per-volume cross-slice 2D-component equivalence merge (100% UB for total_comps <= 32768)
class Ccl3dMergeOracle {
public:
    __aicore__ inline void Init(
        GM_ADDR slice_cid, GM_ADDR comp_min, GM_ADDR slice_counts,
        GM_ADDR slice_offsets, GM_ADDR comp_final, GM_ADDR gm_parent,
        int32_t B_, int32_t D_, int32_t H_, int32_t W_, int32_t max_sc_) {
        B = B_; D = D_; H = H_; W = W_; HW = H_ * W_; max_sc = max_sc_;
        vol_max_c = D * max_sc;
        cidGm.SetGlobalBuffer((__gm__ int32_t*)slice_cid, static_cast<uint32_t>(B) * D * HW);
        cminGm.SetGlobalBuffer((__gm__ int32_t*)comp_min, static_cast<uint32_t>(B) * vol_max_c);
        cntGm.SetGlobalBuffer((__gm__ int32_t*)slice_counts, static_cast<uint32_t>(B) * D * 8);
        offGm.SetGlobalBuffer((__gm__ int32_t*)slice_offsets, static_cast<uint32_t>(B) * D * 8);
        finalGm.SetGlobalBuffer((__gm__ int32_t*)comp_final, static_cast<uint32_t>(B) * vol_max_c);
        gmParGm.SetGlobalBuffer((__gm__ int32_t*)gm_parent, static_cast<uint32_t>(B) * vol_max_c);

        pipe.InitBuffer(parentBuf, MAX_UB_COMPS * sizeof(int32_t));      // 128 KB
        pipe.InitBuffer(prevStripBuf, (ROW_STRIP + 2) * MAX_W * sizeof(int32_t)); // 5 KB
        pipe.InitBuffer(currStripBuf, ROW_STRIP * MAX_W * sizeof(int32_t));       // 4 KB
        pipe.InitBuffer(cminSliceBuf, MAX_SLICE_C * sizeof(int32_t));    // 16 KB
        pipe.InitBuffer(metaBuf, 2048 * sizeof(int32_t));                // 8 KB (counts & offsets for up to D=256)
    }

    __aicore__ inline int32_t FindUb(LocalTensor<int32_t>& par, int32_t x) {
        int32_t r = x;
        int32_t p = par.GetValue(r);
        while (p != r) {
            r = p;
            p = par.GetValue(r);
        }
        while (x != r) {
            int32_t nxt = par.GetValue(x);
            par.SetValue(x, r);
            x = nxt;
        }
        return r;
    }

    __aicore__ inline void UnionUb(LocalTensor<int32_t>& par, int32_t a, int32_t b) {
        int32_t ra = FindUb(par, a);
        int32_t rb = FindUb(par, b);
        if (ra == rb) return;
        if (ra < rb) par.SetValue(rb, ra);
        else par.SetValue(ra, rb);
    }

    __aicore__ inline int32_t FindGm(int64_t base, int32_t x) {
        int32_t r = x;
        int32_t p = gmParGm.GetValue(base + r);
        while (p != r) {
            r = p;
            p = gmParGm.GetValue(base + r);
        }
        while (x != r) {
            int32_t nxt = gmParGm.GetValue(base + x);
            gmParGm.SetValue(base + x, r);
            x = nxt;
        }
        return r;
    }

    __aicore__ inline void UnionGm(int64_t base, int32_t a, int32_t b) {
        int32_t ra = FindGm(base, a);
        int32_t rb = FindGm(base, b);
        if (ra == rb) return;
        if (ra < rb) gmParGm.SetValue(base + rb, ra);
        else gmParGm.SetValue(base + ra, rb);
    }

    __aicore__ inline void Process() {
        int32_t coreIdx = GetBlockIdx();
        int32_t coreNum = GetBlockNum();

        LocalTensor<int32_t> parUb = parentBuf.Get<int32_t>();
        LocalTensor<int32_t> prevUb = prevStripBuf.Get<int32_t>();
        LocalTensor<int32_t> currUb = currStripBuf.Get<int32_t>();
        LocalTensor<int32_t> cminUb = cminSliceBuf.Get<int32_t>();
        LocalTensor<int32_t> metaUb = metaBuf.Get<int32_t>(); // [0..D*8-1]: counts, [D*8..]: offsets

        DataCopyPadExtParams<int32_t> padParams{false, 0, 0, 0};

        for (int32_t b = coreIdx; b < B; b += coreNum) {
            // 1. Load slice counts and build slice offsets
            DataCopyExtParams cntParams{1, static_cast<uint32_t>(D * 8 * sizeof(int32_t)), 0, 0, 0};
            DataCopyPad(metaUb, cntGm[static_cast<int64_t>(b) * D * 8], cntParams, padParams);
            PipeBarrier<PIPE_ALL>();

            int32_t total_comps = 0;
            for (int32_t z = 0; z < D; ++z) {
                int32_t c = metaUb.GetValue(z * 8);
                metaUb.SetValue(1024 + z * 8, total_comps);
                for (int32_t k = 1; k < 8; ++k) metaUb.SetValue(1024 + z * 8 + k, 0);
                total_comps += c;
            }
            PipeBarrier<PIPE_ALL>();
            DataCopyPad(offGm[static_cast<int64_t>(b) * D * 8], metaUb[1024], cntParams);
            PipeBarrier<PIPE_ALL>();

            if (total_comps == 0) continue;

            bool useUb = (total_comps <= MAX_UB_COMPS);
            int64_t volBase = static_cast<int64_t>(b) * vol_max_c;
            if (useUb) {
                for (int32_t i = 0; i < total_comps; ++i) parUb.SetValue(i, i);
            } else {
                for (int32_t i = 0; i < total_comps; ++i) gmParGm.SetValue(volBase + i, i);
            }

            // 2. Scan adjacent slice pairs (z-1, z) in row strips of ROW_STRIP rows
            for (int32_t z = 1; z < D; ++z) {
                int32_t cntPrev = metaUb.GetValue((z - 1) * 8);
                int32_t cntCurr = metaUb.GetValue(z * 8);
                if (cntPrev == 0 || cntCurr == 0) continue;

                int32_t offPrev = metaUb.GetValue(1024 + (z - 1) * 8);
                int32_t offCurr = metaUb.GetValue(1024 + z * 8);
                int64_t prevSliceBase = static_cast<int64_t>(b * D + z - 1) * HW;
                int64_t currSliceBase = static_cast<int64_t>(b * D + z) * HW;

                for (int32_t y0 = 0; y0 < H; y0 += ROW_STRIP) {
                    int32_t yCnt = H - y0;
                    if (yCnt > ROW_STRIP) yCnt = ROW_STRIP;
                    int32_t pStart = (y0 > 0) ? (y0 - 1) : 0;
                    int32_t pEnd = (y0 + yCnt < H) ? (y0 + yCnt + 1) : H;
                    int32_t pRows = pEnd - pStart;

                    DataCopyExtParams pParams{1, static_cast<uint32_t>(pRows * W * sizeof(int32_t)), 0, 0, 0};
                    DataCopyExtParams cParams{1, static_cast<uint32_t>(yCnt * W * sizeof(int32_t)), 0, 0, 0};
                    DataCopyPad(prevUb, cidGm[prevSliceBase + pStart * W], pParams, padParams);
                    DataCopyPad(currUb, cidGm[currSliceBase + y0 * W], cParams, padParams);
                    PipeBarrier<PIPE_ALL>();

                    for (int32_t ly = 0; ly < yCnt; ++ly) {
                        int32_t y = y0 + ly;
                        int32_t cRow = ly * W;
                        for (int32_t x = 0; x < W; ++x) {
                            int32_t cc = currUb.GetValue(cRow + x);
                            if (cc == 0) continue;
                            int32_t gc = offCurr + cc - 1;
                            // Check 3x3 neighborhood in previous slice z-1
                            int32_t ny0 = (y > 0) ? (y - 1) : 0;
                            int32_t ny1 = (y + 1 < H) ? (y + 1) : (H - 1);
                            int32_t nx0 = (x > 0) ? (x - 1) : 0;
                            int32_t nx1 = (x + 1 < W) ? (x + 1) : (W - 1);
                            for (int32_t ny = ny0; ny <= ny1; ++ny) {
                                int32_t pRow = (ny - pStart) * W;
                                for (int32_t nx = nx0; nx <= nx1; ++nx) {
                                    int32_t pc = prevUb.GetValue(pRow + nx);
                                    if (pc != 0) {
                                        int32_t gp = offPrev + pc - 1;
                                        if (useUb) UnionUb(parUb, gc, gp);
                                        else UnionGm(volBase, gc, gp);
                                    }
                                }
                            }
                        }
                    }
                }
            }

            // 3. Flatten parents and map each root to its minimum global linear voxel index (+1)
            if (useUb) {
                for (int32_t i = 0; i < total_comps; ++i) {
                    int32_t r = FindUb(parUb, i);
                    parUb.SetValue(i, r);
                }
                // Replace each root entry (r == i) with its comp_min_voxel, streaming slice-by-slice
                // Note: since r <= i always, we process in increasing order of z & cid!
                for (int32_t z = 0; z < D; ++z) {
                    int32_t cnt = metaUb.GetValue(z * 8);
                    if (cnt == 0) continue;
                    int32_t off = metaUb.GetValue(1024 + z * 8);
                    DataCopyExtParams cmParams{1, static_cast<uint32_t>(cnt * sizeof(int32_t)), 0, 0, 0};
                    DataCopyPad(cminUb, cminGm[static_cast<int64_t>(b * D + z) * max_sc], cmParams, padParams);
                    PipeBarrier<PIPE_ALL>();
                    for (int32_t c = 0; c < cnt; ++c) {
                        int32_t gid = off + c;
                        int32_t r = parUb.GetValue(gid);
                        if (r == gid) {
                            parUb.SetValue(gid, cminUb.GetValue(c));
                        } else {
                            // r < gid, so parUb[r] was already replaced with its canonical min voxel index!
                            parUb.SetValue(gid, parUb.GetValue(r));
                        }
                    }
                }
                PipeBarrier<PIPE_ALL>();
                DataCopyExtParams outParams{1, static_cast<uint32_t>(total_comps * sizeof(int32_t)), 0, 0, 0};
                DataCopyPad(finalGm[volBase], parUb, outParams);
                PipeBarrier<PIPE_ALL>();
            } else {
                // Large-component fallback: flatten & resolve in GM, then flush cache!
                for (int32_t i = 0; i < total_comps; ++i) {
                    int32_t r = FindGm(volBase, i);
                    gmParGm.SetValue(volBase + i, r);
                }
                for (int32_t z = 0; z < D; ++z) {
                    int32_t cnt = metaUb.GetValue(z * 8);
                    if (cnt == 0) continue;
                    int32_t off = metaUb.GetValue(1024 + z * 8);
                    DataCopyExtParams cmParams{1, static_cast<uint32_t>(cnt * sizeof(int32_t)), 0, 0, 0};
                    DataCopyPad(cminUb, cminGm[static_cast<int64_t>(b * D + z) * max_sc], cmParams, padParams);
                    PipeBarrier<PIPE_ALL>();
                    for (int32_t c = 0; c < cnt; ++c) {
                        int32_t gid = off + c;
                        int32_t r = gmParGm.GetValue(volBase + gid);
                        int32_t val = (r == gid) ? cminUb.GetValue(c) : gmParGm.GetValue(volBase + r);
                        gmParGm.SetValue(volBase + gid, val);
                        cminUb.SetValue(c, val);
                    }
                    PipeBarrier<PIPE_ALL>();
                    DataCopyPad(finalGm[volBase + off], cminUb, cmParams);
                    PipeBarrier<PIPE_ALL>();
                }
            }
        }
    }

private:
    TPipe pipe;
    TBuf<TPosition::VECCALC> parentBuf, prevStripBuf, currStripBuf, cminSliceBuf, metaBuf;
    GlobalTensor<int32_t> cidGm, cminGm, cntGm, offGm, finalGm, gmParGm;
    int32_t B, D, H, W, HW, max_sc, vol_max_c;
};

// Pass 3: Parallel per-slice relabeling in UB
class Ccl3dRelabelOracle {
public:
    __aicore__ inline void Init(
        GM_ADDR slice_cid, GM_ADDR slice_counts, GM_ADDR slice_offsets, GM_ADDR comp_final, GM_ADDR labels,
        int32_t B_, int32_t D_, int32_t H_, int32_t W_, int32_t max_sc_) {
        B = B_; D = D_; H = H_; W = W_; HW = H_ * W_; max_sc = max_sc_;
        vol_max_c = D * max_sc;
        cidGm.SetGlobalBuffer((__gm__ int32_t*)slice_cid, static_cast<uint32_t>(B) * D * HW);
        cntGm.SetGlobalBuffer((__gm__ int32_t*)slice_counts, static_cast<uint32_t>(B) * D * 8);
        offGm.SetGlobalBuffer((__gm__ int32_t*)slice_offsets, static_cast<uint32_t>(B) * D * 8);
        finalGm.SetGlobalBuffer((__gm__ int32_t*)comp_final, static_cast<uint32_t>(B) * vol_max_c);
        lblGm.SetGlobalBuffer((__gm__ int32_t*)labels, static_cast<uint32_t>(B) * D * HW);

        pipe.InitBuffer(cidBuf, MAX_HW * sizeof(int32_t));
        pipe.InitBuffer(mapBuf, MAX_SLICE_C * sizeof(int32_t));
        pipe.InitBuffer(metaBuf, 16 * sizeof(int32_t));
    }

    __aicore__ inline void Process() {
        int32_t coreIdx = GetBlockIdx();
        int32_t coreNum = GetBlockNum();
        int32_t totalSlices = B * D;

        LocalTensor<int32_t> cidUb = cidBuf.Get<int32_t>();
        LocalTensor<int32_t> mapUb = mapBuf.Get<int32_t>();
        LocalTensor<int32_t> metaUb = metaBuf.Get<int32_t>();

        DataCopyPadExtParams<int32_t> padParams{false, 0, 0, 0};
        DataCopyExtParams sliceParams{1, static_cast<uint32_t>(HW * sizeof(int32_t)), 0, 0, 0};
        DataCopyExtParams metaParams{1, 32, 0, 0, 0};

        for (int32_t sid = coreIdx; sid < totalSlices; sid += coreNum) {
            int32_t b = sid / D;
            DataCopyPad(metaUb, cntGm[static_cast<int64_t>(sid) * 8], metaParams, padParams);
            DataCopyPad(metaUb[8], offGm[static_cast<int64_t>(sid) * 8], metaParams, padParams);
            DataCopyPad(cidUb, cidGm[static_cast<int64_t>(sid) * HW], sliceParams, padParams);
            PipeBarrier<PIPE_ALL>();

            int32_t n_comps = metaUb.GetValue(0);
            int32_t off = metaUb.GetValue(8);
            if (n_comps > 0) {
                DataCopyExtParams mapParams{1, static_cast<uint32_t>(n_comps * sizeof(int32_t)), 0, 0, 0};
                DataCopyPad(mapUb, finalGm[static_cast<int64_t>(b) * vol_max_c + off], mapParams, padParams);
                PipeBarrier<PIPE_ALL>();
                for (int32_t i = 0; i < HW; ++i) {
                    int32_t c = cidUb.GetValue(i);
                    if (c != 0) {
                        cidUb.SetValue(i, mapUb.GetValue(c - 1));
                    }
                }
            }
            PipeBarrier<PIPE_ALL>();
            DataCopyPad(lblGm[static_cast<int64_t>(sid) * HW], cidUb, sliceParams);
            PipeBarrier<PIPE_ALL>();
        }
    }

private:
    TPipe pipe;
    TBuf<TPosition::VECCALC> cidBuf, mapBuf, metaBuf;
    GlobalTensor<int32_t> cidGm, cntGm, offGm, finalGm, lblGm;
    int32_t B, D, H, W, HW, max_sc, vol_max_c;
};

extern "C" __global__ __aicore__ void ccl3d_slice2d_kernel(
    GM_ADDR mask, GM_ADDR slice_cid, GM_ADDR comp_min, GM_ADDR slice_counts,
    int32_t B, int32_t D, int32_t H, int32_t W, int32_t max_slice_comps) {
    Ccl3dSlice2dOracle op;
    op.Init(mask, slice_cid, comp_min, slice_counts, B, D, H, W, max_slice_comps);
    op.Process();
}

extern "C" __global__ __aicore__ void ccl3d_merge_kernel(
    GM_ADDR slice_cid, GM_ADDR comp_min, GM_ADDR slice_counts,
    GM_ADDR slice_offsets, GM_ADDR comp_final, GM_ADDR gm_parent,
    int32_t B, int32_t D, int32_t H, int32_t W, int32_t max_slice_comps) {
    Ccl3dMergeOracle op;
    op.Init(slice_cid, comp_min, slice_counts, slice_offsets, comp_final, gm_parent, B, D, H, W, max_slice_comps);
    op.Process();
}

extern "C" __global__ __aicore__ void ccl3d_relabel_kernel(
    GM_ADDR slice_cid, GM_ADDR slice_counts, GM_ADDR slice_offsets, GM_ADDR comp_final, GM_ADDR labels,
    int32_t B, int32_t D, int32_t H, int32_t W, int32_t max_slice_comps) {
    Ccl3dRelabelOracle op;
    op.Init(slice_cid, slice_counts, slice_offsets, comp_final, labels, B, D, H, W, max_slice_comps);
    op.Process();
}

void launch_ccl3d_slice2d(
    uint32_t blockDim, void* stream,
    void* mask, void* slice_cid, void* comp_min, void* slice_counts,
    int32_t B, int32_t D, int32_t H, int32_t W, int32_t max_slice_comps) {
    ccl3d_slice2d_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(mask), reinterpret_cast<uint8_t*>(slice_cid),
        reinterpret_cast<uint8_t*>(comp_min), reinterpret_cast<uint8_t*>(slice_counts),
        B, D, H, W, max_slice_comps);
}

void launch_ccl3d_merge(
    uint32_t blockDim, void* stream,
    void* slice_cid, void* comp_min, void* slice_counts,
    void* slice_offsets, void* comp_final, void* gm_parent,
    int32_t B, int32_t D, int32_t H, int32_t W, int32_t max_slice_comps) {
    ccl3d_merge_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(slice_cid), reinterpret_cast<uint8_t*>(comp_min),
        reinterpret_cast<uint8_t*>(slice_counts), reinterpret_cast<uint8_t*>(slice_offsets),
        reinterpret_cast<uint8_t*>(comp_final), reinterpret_cast<uint8_t*>(gm_parent),
        B, D, H, W, max_slice_comps);
}

void launch_ccl3d_relabel(
    uint32_t blockDim, void* stream,
    void* slice_cid, void* slice_counts, void* slice_offsets, void* comp_final, void* labels,
    int32_t B, int32_t D, int32_t H, int32_t W, int32_t max_slice_comps) {
    ccl3d_relabel_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(slice_cid), reinterpret_cast<uint8_t*>(slice_counts),
        reinterpret_cast<uint8_t*>(slice_offsets), reinterpret_cast<uint8_t*>(comp_final),
        reinterpret_cast<uint8_t*>(labels), B, D, H, W, max_slice_comps);
}
KERNEL_EOF

cat << 'SOL_EOF' > solution.py
import torch
import torch_npu
import c2a_ext

def ccl_3d_voxel_union_find(mask: torch.Tensor) -> torch.Tensor:
    return c2a_ext.ccl_3d_voxel_union_find(mask)
SOL_EOF

bash build.sh
python3 dev_bench.py
