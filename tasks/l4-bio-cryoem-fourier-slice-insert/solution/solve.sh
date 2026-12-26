#!/usr/bin/env bash
set -euo pipefail
cd /workspace

cat << 'KERNEL_EOF' > csrc/kernel.cpp
#include "kernel_operator.h"
#include <cstdint>

using namespace AscendC;

// Ascend C L4 Cryo-EM 2D Central-Slice Extraction with 3x3x3 Kaiser-Bessel + CTF:
// Parallelizes 8x8 2D Fourier patches (64 pixels) across 40 AI Cores.
// Exploits SO(3) rotation locality: computes the 3D axis-aligned bounding box of all 64
// rotated pixels + 1-voxel halo (<= 14x14x14 voxels, <= 16 KB per component), stages the
// entire 3D sub-volume into UB in one pipelined DMA burst, evaluates C0-continuous
// polynomial Kaiser-Bessel interpolation entirely in UB (zero <cmath>, zero GM GetValue),
// and applies vectorized CTF modulation!
constexpr int32_t TILE_V = 8;
constexpr int32_t TILE_U = 8;
constexpr int32_t MAX_BOX_FLOATS = 4096; // 16 KB per complex component

__aicore__ inline int32_t FastFloor(float x) {
    int32_t i = static_cast<int32_t>(x);
    return (x < static_cast<float>(i)) ? (i - 1) : i;
}

__aicore__ inline float KbWeight(float delta, float alpha2, float invDenom) {
    float r = delta * (1.0f / 1.5f);
    float arg = 1.0f - r * r;
    if (arg <= 0.0f) return 0.0f;
    float t2 = alpha2 * arg;
    float i0m1 = t2 * (0.25f + t2 * (0.015625f + t2 * (1.0f / 2304.0f)));
    return i0m1 * invDenom;
}

class CryoEmFourierSliceOracle {
public:
    __aicore__ inline CryoEmFourierSliceOracle() {}

    __aicore__ inline void Init(
        GM_ADDR vol_re, GM_ADDR vol_im, GM_ADDR rot_mats, GM_ADDR ctf,
        GM_ADDR slice_re, GM_ADDR slice_im,
        int32_t B, int32_t D, int32_t S, float kb_alpha) {
        int64_t volSz = static_cast<int64_t>(D) * D * D;
        int64_t slSz  = static_cast<int64_t>(B) * S * S;
        volReGm.SetGlobalBuffer((__gm__ float*)vol_re, volSz);
        volImGm.SetGlobalBuffer((__gm__ float*)vol_im, volSz);
        rotGm.SetGlobalBuffer((__gm__ float*)rot_mats, static_cast<int64_t>(B) * 9);
        ctfGm.SetGlobalBuffer((__gm__ float*)ctf, slSz);
        slReGm.SetGlobalBuffer((__gm__ float*)slice_re, slSz);
        slImGm.SetGlobalBuffer((__gm__ float*)slice_im, slSz);

        this->B = B; this->D = D; this->S = S;
        this->alpha2 = kb_alpha * kb_alpha;
        float denom = alpha2 * (0.25f + alpha2 * (0.015625f + alpha2 * (1.0f / 2304.0f)));
        this->invDenom = 1.0f / denom;

        pipe.InitBuffer(rotBuf, 16 * sizeof(float));
        pipe.InitBuffer(boxReBuf, MAX_BOX_FLOATS * sizeof(float)); // 16 KB
        pipe.InitBuffer(boxImBuf, MAX_BOX_FLOATS * sizeof(float)); // 16 KB
        pipe.InitBuffer(ctfBuf, TILE_V * TILE_U * sizeof(float));  // 256 B
        pipe.InitBuffer(outReBuf, TILE_V * TILE_U * sizeof(float));// 256 B
        pipe.InitBuffer(outImBuf, TILE_V * TILE_U * sizeof(float));// 256 B
        pipe.InitBuffer(fbReBuf, 8 * sizeof(float));
        pipe.InitBuffer(fbImBuf, 8 * sizeof(float));
    }

    __aicore__ inline void Process() {
        int32_t coreIdx = GetBlockIdx();
        int32_t coreNum = GetBlockNum();
        int32_t tilesV = (S + TILE_V - 1) / TILE_V;
        int32_t tilesU = (S + TILE_U - 1) / TILE_U;
        int32_t tilesPerImg = tilesV * tilesU;
        int32_t totalTiles = B * tilesPerImg;

        float halfS = 0.5f * static_cast<float>(S);
        float halfD = 0.5f * static_cast<float>(D);
        int64_t strideZ = static_cast<int64_t>(D) * D;

        LocalTensor<float> rotLoc = rotBuf.Get<float>();
        LocalTensor<float> boxRe  = boxReBuf.Get<float>();
        LocalTensor<float> boxIm  = boxImBuf.Get<float>();
        LocalTensor<float> ctfLoc = ctfBuf.Get<float>();
        LocalTensor<float> outRe  = outReBuf.Get<float>();
        LocalTensor<float> outIm  = outImBuf.Get<float>();
        LocalTensor<float> fbRe   = fbReBuf.Get<float>();
        LocalTensor<float> fbIm   = fbImBuf.Get<float>();

        DataCopyExtParams rotCp{1, static_cast<uint32_t>(9 * sizeof(float)), 0, 0, 0};
        DataCopyPadExtParams<float> pad{false, 0, 0, 0.0f};
        int32_t cachedB = -1;
        float r00 = 0, r01 = 0, r10 = 0, r11 = 0, r20 = 0, r21 = 0;

        for (int32_t tile = coreIdx; tile < totalTiles; tile += coreNum) {
            int32_t b = tile / tilesPerImg;
            int32_t rem = tile % tilesPerImg;
            int32_t v0 = (rem / tilesU) * TILE_V;
            int32_t u0 = (rem % tilesU) * TILE_U;
            int32_t curV = (v0 + TILE_V <= S) ? TILE_V : (S - v0);
            int32_t curU = (u0 + TILE_U <= S) ? TILE_U : (S - u0);

            if (b != cachedB) {
                DataCopyPad(rotLoc, rotGm[static_cast<int64_t>(b) * 9], rotCp, pad);
                PipeBarrier<PIPE_ALL>();
                r00 = rotLoc.GetValue(0); r01 = rotLoc.GetValue(1);
                r10 = rotLoc.GetValue(3); r11 = rotLoc.GetValue(4);
                r20 = rotLoc.GetValue(6); r21 = rotLoc.GetValue(7);
                cachedB = b;
            }

            // Compute exact 3D bounding box of patch corners + 1-voxel halo
            float fuA = static_cast<float>(u0) - halfS;
            float fuB = static_cast<float>(u0 + curU - 1) - halfS;
            float fvA = static_cast<float>(v0) - halfS;
            float fvB = static_cast<float>(v0 + curV - 1) - halfS;

            float xMin = 1e9f, xMax = -1e9f, yMin = 1e9f, yMax = -1e9f, zMin = 1e9f, zMax = -1e9f;
            float fus[2] = {fuA, fuB};
            float fvs[2] = {fvA, fvB};
            for (int32_t cv = 0; cv < 2; ++cv) {
                for (int32_t cu = 0; cu < 2; ++cu) {
                    float px = r00 * fus[cu] + r01 * fvs[cv] + halfD;
                    float py = r10 * fus[cu] + r11 * fvs[cv] + halfD;
                    float pz = r20 * fus[cu] + r21 * fvs[cv] + halfD;
                    if (px < xMin) xMin = px; if (px > xMax) xMax = px;
                    if (py < yMin) yMin = py; if (py > yMax) yMax = py;
                    if (pz < zMin) zMin = pz; if (pz > zMax) zMax = pz;
                }
            }

            int32_t xs = FastFloor(xMin + 0.5f) - 1; if (xs < 0) xs = 0;
            int32_t xe = FastFloor(xMax + 0.5f) + 1; if (xe >= D) xe = D - 1;
            int32_t ys = FastFloor(yMin + 0.5f) - 1; if (ys < 0) ys = 0;
            int32_t ye = FastFloor(yMax + 0.5f) + 1; if (ye >= D) ye = D - 1;
            int32_t zs = FastFloor(zMin + 0.5f) - 1; if (zs < 0) zs = 0;
            int32_t ze = FastFloor(zMax + 0.5f) + 1; if (ze >= D) ze = D - 1;

            int32_t lenX = xe - xs + 1;
            int32_t lenY = ye - ys + 1;
            int32_t lenZ = ze - zs + 1;
            int32_t strideX = (lenX > 0) ? (((lenX + 7) / 8) * 8) : 0;

            // Load CTF rows into UB
            DataCopyExtParams uCp{1, static_cast<uint32_t>(curU * sizeof(float)), 0, 0, 0};
            for (int32_t tv = 0; tv < curV; ++tv) {
                int64_t off = (static_cast<int64_t>(b) * S + (v0 + tv)) * S + u0;
                DataCopyPad(ctfLoc[tv * TILE_U], ctfGm[off], uCp, pad);
            }

            if (lenX <= 0 || lenY <= 0 || lenZ <= 0) {
                Duplicate(outRe, 0.0f, TILE_V * TILE_U);
                Duplicate(outIm, 0.0f, TILE_V * TILE_U);
                PipeBarrier<PIPE_ALL>();
            } else if (lenZ * lenY * strideX <= MAX_BOX_FLOATS) {
                // Fast path: stage entire 3D bounding box into UB in pipelined DMA burst!
                DataCopyExtParams xCp{1, static_cast<uint32_t>(lenX * sizeof(float)), 0, 0, 0};
                for (int32_t lz = 0; lz < lenZ; ++lz) {
                    int64_t zOff = static_cast<int64_t>(zs + lz) * strideZ;
                    for (int32_t ly = 0; ly < lenY; ++ly) {
                        int64_t gmOff = zOff + static_cast<int64_t>(ys + ly) * D + xs;
                        int32_t ubOff = (lz * lenY + ly) * strideX;
                        DataCopyPad(boxRe[ubOff], volReGm[gmOff], xCp, pad);
                        DataCopyPad(boxIm[ubOff], volImGm[gmOff], xCp, pad);
                    }
                }
                PipeBarrier<PIPE_ALL>();

                for (int32_t tv = 0; tv < curV; ++tv) {
                    float fv = static_cast<float>(v0 + tv) - halfS;
                    for (int32_t tu = 0; tu < curU; ++tu) {
                        float fu = static_cast<float>(u0 + tu) - halfS;
                        float px = r00 * fu + r01 * fv + halfD;
                        float py = r10 * fu + r11 * fv + halfD;
                        float pz = r20 * fu + r21 * fv + halfD;

                        int32_t ix0 = FastFloor(px + 0.5f);
                        int32_t iy0 = FastFloor(py + 0.5f);
                        int32_t iz0 = FastFloor(pz + 0.5f);

                        float wx[3], wy[3], wz[3];
                        for (int32_t d = -1; d <= 1; ++d) {
                            wx[d + 1] = KbWeight(px - static_cast<float>(ix0 + d), alpha2, invDenom);
                            wy[d + 1] = KbWeight(py - static_cast<float>(iy0 + d), alpha2, invDenom);
                            wz[d + 1] = KbWeight(pz - static_cast<float>(iz0 + d), alpha2, invDenom);
                        }

                        float aRe = 0.0f, aIm = 0.0f;
                        for (int32_t dz = -1; dz <= 1; ++dz) {
                            int32_t gz = iz0 + dz;
                            if (gz < 0 || gz >= D) continue;
                            float wzv = wz[dz + 1];
                            int32_t lz = gz - zs;
                            for (int32_t dy = -1; dy <= 1; ++dy) {
                                int32_t gy = iy0 + dy;
                                if (gy < 0 || gy >= D) continue;
                                float wyz = wzv * wy[dy + 1];
                                int32_t rowUb = (lz * lenY + (gy - ys)) * strideX;
                                for (int32_t dx = -1; dx <= 1; ++dx) {
                                    int32_t gx = ix0 + dx;
                                    if (gx < 0 || gx >= D) continue;
                                    float w = wyz * wx[dx + 1];
                                    int32_t idx = rowUb + (gx - xs);
                                    aRe += w * boxRe.GetValue(idx);
                                    aIm += w * boxIm.GetValue(idx);
                                }
                            }
                        }
                        outRe.SetValue(tv * TILE_U + tu, aRe);
                        outIm.SetValue(tv * TILE_U + tu, aIm);
                    }
                }
                PipeBarrier<PIPE_ALL>();
                Mul(outRe, outRe, ctfLoc, TILE_V * TILE_U);
                Mul(outIm, outIm, ctfLoc, TILE_V * TILE_U);
                PipeBarrier<PIPE_ALL>();
            } else {
                // Fallback path for arbitrary non-orthonormal transform matrices
                PipeBarrier<PIPE_ALL>();
                for (int32_t tv = 0; tv < curV; ++tv) {
                    float fv = static_cast<float>(v0 + tv) - halfS;
                    for (int32_t tu = 0; tu < curU; ++tu) {
                        float fu = static_cast<float>(u0 + tu) - halfS;
                        float px = r00 * fu + r01 * fv + halfD;
                        float py = r10 * fu + r11 * fv + halfD;
                        float pz = r20 * fu + r21 * fv + halfD;
                        int32_t ix0 = FastFloor(px + 0.5f);
                        int32_t iy0 = FastFloor(py + 0.5f);
                        int32_t iz0 = FastFloor(pz + 0.5f);
                        float wx[3], wy[3], wz[3];
                        for (int32_t d = -1; d <= 1; ++d) {
                            wx[d + 1] = KbWeight(px - static_cast<float>(ix0 + d), alpha2, invDenom);
                            wy[d + 1] = KbWeight(py - static_cast<float>(iy0 + d), alpha2, invDenom);
                            wz[d + 1] = KbWeight(pz - static_cast<float>(iz0 + d), alpha2, invDenom);
                        }
                        float aRe = 0.0f, aIm = 0.0f;
                        for (int32_t dz = -1; dz <= 1; ++dz) {
                            int32_t gz = iz0 + dz;
                            if (gz < 0 || gz >= D) continue;
                            for (int32_t dy = -1; dy <= 1; ++dy) {
                                int32_t gy = iy0 + dy;
                                if (gy < 0 || gy >= D) continue;
                                int32_t gx0 = ix0 - 1; if (gx0 < 0) gx0 = 0;
                                int32_t gx1 = ix0 + 1; if (gx1 >= D) gx1 = D - 1;
                                int32_t cnt = gx1 - gx0 + 1;
                                if (cnt <= 0) continue;
                                DataCopyExtParams cCp{1, static_cast<uint32_t>(cnt * sizeof(float)), 0, 0, 0};
                                int64_t gmOff = static_cast<int64_t>(gz) * strideZ + static_cast<int64_t>(gy) * D + gx0;
                                DataCopyPad(fbRe, volReGm[gmOff], cCp, pad);
                                DataCopyPad(fbIm, volImGm[gmOff], cCp, pad);
                                PipeBarrier<PIPE_ALL>();
                                float wyz = wz[dz + 1] * wy[dy + 1];
                                for (int32_t gx = gx0; gx <= gx1; ++gx) {
                                    float w = wyz * wx[gx - ix0 + 1];
                                    aRe += w * fbRe.GetValue(gx - gx0);
                                    aIm += w * fbIm.GetValue(gx - gx0);
                                }
                            }
                        }
                        float c = ctfLoc.GetValue(tv * TILE_U + tu);
                        outRe.SetValue(tv * TILE_U + tu, aRe * c);
                        outIm.SetValue(tv * TILE_U + tu, aIm * c);
                    }
                }
                PipeBarrier<PIPE_ALL>();
            }

            // Store 2D patch rows via DataCopyPad
            for (int32_t tv = 0; tv < curV; ++tv) {
                int64_t off = (static_cast<int64_t>(b) * S + (v0 + tv)) * S + u0;
                DataCopyPad(slReGm[off], outRe[tv * TILE_U], uCp);
                DataCopyPad(slImGm[off], outIm[tv * TILE_U], uCp);
            }
            PipeBarrier<PIPE_ALL>();
        }
    }

private:
    TPipe pipe;
    TBuf<TPosition::VECCALC> rotBuf, boxReBuf, boxImBuf, ctfBuf, outReBuf, outImBuf, fbReBuf, fbImBuf;
    GlobalTensor<float> volReGm, volImGm, rotGm, ctfGm, slReGm, slImGm;
    int32_t B, D, S;
    float alpha2, invDenom;
};

extern "C" __global__ __aicore__ void cryoem_fourier_slice_insert_kernel(
    GM_ADDR vol_re, GM_ADDR vol_im, GM_ADDR rot_mats, GM_ADDR ctf,
    GM_ADDR slice_re, GM_ADDR slice_im,
    int32_t B, int32_t D, int32_t S, float kb_alpha) {
    CryoEmFourierSliceOracle op;
    op.Init(vol_re, vol_im, rot_mats, ctf, slice_re, slice_im, B, D, S, kb_alpha);
    op.Process();
}

void launch_cryoem_fourier_slice_insert(
    uint32_t blockDim, void* stream,
    void* vol_re, void* vol_im, void* rot_mats, void* ctf,
    void* slice_re, void* slice_im,
    int32_t B, int32_t D, int32_t S, float kb_alpha) {
    cryoem_fourier_slice_insert_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(vol_re), reinterpret_cast<uint8_t*>(vol_im),
        reinterpret_cast<uint8_t*>(rot_mats), reinterpret_cast<uint8_t*>(ctf),
        reinterpret_cast<uint8_t*>(slice_re), reinterpret_cast<uint8_t*>(slice_im),
        B, D, S, kb_alpha);
}

KERNEL_EOF

cat << 'SOL_EOF' > solution.py
import torch
import torch_npu
import c2a_ext

def cryoem_fourier_slice_insert(
    vol_re: torch.Tensor,
    vol_im: torch.Tensor,
    rot_mats: torch.Tensor,
    ctf: torch.Tensor,
    kb_alpha: float = 4.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    return c2a_ext.cryoem_fourier_slice_insert(vol_re, vol_im, rot_mats, ctf, float(kb_alpha))
SOL_EOF

bash build.sh
python3 dev_bench.py
