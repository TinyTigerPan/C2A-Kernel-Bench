#!/usr/bin/env bash
set -euo pipefail
cd /workspace

cat << 'KERNEL_EOF' > csrc/kernel.cpp
#include "kernel_operator.h"
#include <cstdint>

using namespace AscendC;

// Clean Ascend C Oracle baseline: TILE_N=64 Gaussians per (cam, tile) work item.
// Uses UB-buffered DataCopy + AscendC vector Rsqrt/Sqrt for math (zero <cmath>!),
// leaving substantial headroom for full 64-lane SIMD covariance/Jacobian algebra,
// multi-camera cov3d reuse, and double-buffering.
constexpr int32_t TILE_N = 64;

__aicore__ inline float ceil_f32(float x) {
    int32_t i = static_cast<int32_t>(x);
    if (static_cast<float>(i) < x) i += 1;
    return static_cast<float>(i);
}

class GsplatProjEwaOracle {
public:
    __aicore__ inline GsplatProjEwaOracle() {}
    __aicore__ inline void Init(
        GM_ADDR means, GM_ADDR quats, GM_ADDR scales, GM_ADDR viewmats, GM_ADDR Ks,
        GM_ADDR radii, GM_ADDR means2d, GM_ADDR depths, GM_ADDR conics, GM_ADDR comps,
        int64_t C, int64_t N, int32_t W, int32_t H,
        float eps2d, float near_p, float far_p, float radius_clip) {
        meansGm.SetGlobalBuffer((__gm__ float*)means, N * 3);
        quatsGm.SetGlobalBuffer((__gm__ float*)quats, N * 4);
        scalesGm.SetGlobalBuffer((__gm__ float*)scales, N * 3);
        viewGm.SetGlobalBuffer((__gm__ float*)viewmats, C * 16);
        kGm.SetGlobalBuffer((__gm__ float*)Ks, C * 9);
        radiiGm.SetGlobalBuffer((__gm__ int32_t*)radii, C * N * 2);
        m2dGm.SetGlobalBuffer((__gm__ float*)means2d, C * N * 2);
        depGm.SetGlobalBuffer((__gm__ float*)depths, C * N);
        conGm.SetGlobalBuffer((__gm__ float*)conics, C * N * 3);
        cmpGm.SetGlobalBuffer((__gm__ float*)comps, C * N);
        this->C = C; this->N = N; this->W = W; this->H = H;
        this->eps2d = eps2d; this->nearP = near_p; this->farP = far_p; this->radClip = radius_clip;

        pipe.InitBuffer(meansBuf, TILE_N * 3 * sizeof(float));
        pipe.InitBuffer(quatsBuf, TILE_N * 4 * sizeof(float));
        pipe.InitBuffer(scalesBuf, TILE_N * 3 * sizeof(float));
        pipe.InitBuffer(viewBuf, 16 * sizeof(float));
        pipe.InitBuffer(kBuf, 16 * sizeof(float));
        pipe.InitBuffer(radiiBuf, TILE_N * 2 * sizeof(int32_t));
        pipe.InitBuffer(m2dBuf, TILE_N * 2 * sizeof(float));
        pipe.InitBuffer(depBuf, TILE_N * sizeof(float));
        pipe.InitBuffer(conBuf, TILE_N * 3 * sizeof(float));
        pipe.InitBuffer(cmpBuf, TILE_N * sizeof(float));
        // Vector math buffers for batch Rsqrt / Sqrt
        pipe.InitBuffer(vIn0Buf, TILE_N * sizeof(float));
        pipe.InitBuffer(vOut0Buf, TILE_N * sizeof(float));
        pipe.InitBuffer(vIn1Buf, TILE_N * sizeof(float));
        pipe.InitBuffer(vOut1Buf, TILE_N * sizeof(float));
        pipe.InitBuffer(vIn2Buf, TILE_N * sizeof(float));
        pipe.InitBuffer(vOut2Buf, TILE_N * sizeof(float));
        pipe.InitBuffer(vIn3Buf, TILE_N * sizeof(float));
        pipe.InitBuffer(vOut3Buf, TILE_N * sizeof(float));
        pipe.InitBuffer(vTmpBuf, TILE_N * sizeof(float));
    }

    __aicore__ inline void Process() {
        int64_t coreIdx = GetBlockIdx();
        int64_t coreNum = GetBlockNum();
        int64_t tilesPerCam = (N + TILE_N - 1) / TILE_N;
        int64_t totalTasks = C * tilesPerCam;

        LocalTensor<float> meansL = meansBuf.Get<float>();
        LocalTensor<float> quatsL = quatsBuf.Get<float>();
        LocalTensor<float> scalesL = scalesBuf.Get<float>();
        LocalTensor<float> viewL = viewBuf.Get<float>();
        LocalTensor<float> kL = kBuf.Get<float>();
        LocalTensor<int32_t> radiiL = radiiBuf.Get<int32_t>();
        LocalTensor<float> m2dL = m2dBuf.Get<float>();
        LocalTensor<float> depL = depBuf.Get<float>();
        LocalTensor<float> conL = conBuf.Get<float>();
        LocalTensor<float> cmpL = cmpBuf.Get<float>();
        LocalTensor<float> vIn0 = vIn0Buf.Get<float>();
        LocalTensor<float> vOut0 = vOut0Buf.Get<float>();
        LocalTensor<float> vIn1 = vIn1Buf.Get<float>();
        LocalTensor<float> vOut1 = vOut1Buf.Get<float>();
        LocalTensor<float> vIn2 = vIn2Buf.Get<float>();
        LocalTensor<float> vOut2 = vOut2Buf.Get<float>();
        LocalTensor<float> vIn3 = vIn3Buf.Get<float>();
        LocalTensor<float> vOut3 = vOut3Buf.Get<float>();
        LocalTensor<float> vTmp = vTmpBuf.Get<float>();

        float arr_c00[TILE_N], arr_c01[TILE_N], arr_c11[TILE_N];
        float arr_m2x[TILE_N], arr_m2y[TILE_N], arr_cz[TILE_N], arr_detb[TILE_N];
        uint8_t arr_valid[TILE_N];

        int64_t lastCid = -1;
        float r00=0,r01=0,r02=0,tx_v=0,r10=0,r11=0,r12=0,ty_v=0,r20=0,r21=0,r22=0,tz_v=0;
        float fx=1,fy=1,cx=0,cy=0,lim_xp=1,lim_xn=1,lim_yp=1,lim_yn=1;

        for (int64_t task = coreIdx; task < totalTasks; task += coreNum) {
            int64_t cid = task / tilesPerCam;
            int64_t tile = task % tilesPerCam;
            int64_t start = tile * TILE_N;
            int32_t cnt = static_cast<int32_t>((N - start < TILE_N) ? (N - start) : TILE_N);

            if (cid != lastCid) {
                DataCopy(viewL, viewGm[cid * 16], 16);
                DataCopyExtParams dpK{1, static_cast<uint32_t>(9 * sizeof(float)), 0, 0, 0};
                DataCopyPadExtParams<float> padK{false, 0, 0, 0.0f};
                DataCopyPad(kL, kGm[cid * 9], dpK, padK);
                PipeBarrier<PIPE_ALL>();
                r00=viewL.GetValue(0); r01=viewL.GetValue(1); r02=viewL.GetValue(2); tx_v=viewL.GetValue(3);
                r10=viewL.GetValue(4); r11=viewL.GetValue(5); r12=viewL.GetValue(6); ty_v=viewL.GetValue(7);
                r20=viewL.GetValue(8); r21=viewL.GetValue(9); r22=viewL.GetValue(10); tz_v=viewL.GetValue(11);
                fx=kL.GetValue(0); fy=kL.GetValue(4); cx=kL.GetValue(2); cy=kL.GetValue(5);
                float tan_fx = 0.5f * static_cast<float>(W) / fx;
                float tan_fy = 0.5f * static_cast<float>(H) / fy;
                lim_xp = (static_cast<float>(W) - cx) / fx + 0.3f * tan_fx;
                lim_xn = cx / fx + 0.3f * tan_fx;
                lim_yp = (static_cast<float>(H) - cy) / fy + 0.3f * tan_fy;
                lim_yn = cy / fy + 0.3f * tan_fy;
                lastCid = cid;
            }

            if (cnt == TILE_N) {
                DataCopy(meansL, meansGm[start * 3], TILE_N * 3);
                DataCopy(quatsL, quatsGm[start * 4], TILE_N * 4);
                DataCopy(scalesL, scalesGm[start * 3], TILE_N * 3);
            } else {
                DataCopyExtParams dp3{1, static_cast<uint32_t>(cnt * 3 * sizeof(float)), 0, 0, 0};
                DataCopyExtParams dp4{1, static_cast<uint32_t>(cnt * 4 * sizeof(float)), 0, 0, 0};
                DataCopyPadExtParams<float> padF{false, 0, 0, 0.0f};
                DataCopyPad(meansL, meansGm[start * 3], dp3, padF);
                DataCopyPad(quatsL, quatsGm[start * 4], dp4, padF);
                DataCopyPad(scalesL, scalesGm[start * 3], dp3, padF);
            }
            PipeBarrier<PIPE_ALL>();

            // Step A: batch quaternion norm^2 -> vector Rsqrt + 1 NR step
            for (int32_t i = 0; i < cnt; ++i) {
                float qw = quatsL.GetValue(i*4+0), qx = quatsL.GetValue(i*4+1);
                float qy = quatsL.GetValue(i*4+2), qz = quatsL.GetValue(i*4+3);
                float n2 = qw*qw + qx*qx + qy*qy + qz*qz;
                vIn0.SetValue(i, (n2 > 1e-12f) ? n2 : 1e-12f);
            }
            for (int32_t i = cnt; i < TILE_N; ++i) vIn0.SetValue(i, 1.0f);
            PipeBarrier<PIPE_ALL>();
            Rsqrt(vOut0, vIn0, TILE_N);
            PipeBarrier<PIPE_V>();
            Mul(vTmp, vOut0, vOut0, TILE_N);
            PipeBarrier<PIPE_V>();
            Mul(vTmp, vTmp, vIn0, TILE_N);
            PipeBarrier<PIPE_V>();
            Muls(vTmp, vTmp, -0.5f, TILE_N);
            PipeBarrier<PIPE_V>();
            Adds(vTmp, vTmp, 1.5f, TILE_N);
            PipeBarrier<PIPE_V>();
            Mul(vOut0, vOut0, vTmp, TILE_N);
            PipeBarrier<PIPE_ALL>();

            // Step B: compute camera transform, 3D cov, EWA 2D cov, det_orig/det_blur
            for (int32_t i = 0; i < cnt; ++i) {
                float mx = meansL.GetValue(i*3+0), my = meansL.GetValue(i*3+1), mz = meansL.GetValue(i*3+2);
                float cx_p = r00*mx + r01*my + r02*mz + tx_v;
                float cy_p = r10*mx + r11*my + r12*mz + ty_v;
                float cz_p = r20*mx + r21*my + r22*mz + tz_v;
                arr_cz[i] = cz_p;
                if (cz_p < nearP || cz_p > farP) {
                    arr_valid[i] = 0;
                    vIn1.SetValue(i, 1.0f); vIn2.SetValue(i, 1.0f); vIn3.SetValue(i, 1.0f);
                    continue;
                }
                float inv_n = vOut0.GetValue(i);
                float qw = quatsL.GetValue(i*4+0)*inv_n, qx = quatsL.GetValue(i*4+1)*inv_n;
                float qy = quatsL.GetValue(i*4+2)*inv_n, qz = quatsL.GetValue(i*4+3)*inv_n;
                float x2 = qx*qx, y2 = qy*qy, z2 = qz*qz;
                float xy = qx*qy, xz = qx*qz, yz = qy*qz, wx = qw*qx, wy = qw*qy, wz = qw*qz;
                float q00 = 1.f - 2.f*(y2+z2), q01 = 2.f*(xy-wz),       q02 = 2.f*(xz+wy);
                float q10 = 2.f*(xy+wz),       q11 = 1.f - 2.f*(x2+z2), q12 = 2.f*(yz-wx);
                float q20 = 2.f*(xz-wy),       q21 = 2.f*(yz+wx),       q22 = 1.f - 2.f*(x2+y2);

                float sx = scalesL.GetValue(i*3+0), sy = scalesL.GetValue(i*3+1), sz = scalesL.GetValue(i*3+2);
                float m00 = (r00*q00 + r01*q10 + r02*q20)*sx, m01 = (r00*q01 + r01*q11 + r02*q21)*sy, m02 = (r00*q02 + r01*q12 + r02*q22)*sz;
                float m10 = (r10*q00 + r11*q10 + r12*q20)*sx, m11 = (r10*q01 + r11*q11 + r12*q21)*sy, m12 = (r10*q02 + r11*q12 + r12*q22)*sz;
                float m20 = (r20*q00 + r21*q10 + r22*q20)*sx, m21 = (r20*q01 + r21*q11 + r22*q21)*sy, m22 = (r20*q02 + r21*q12 + r22*q22)*sz;

                float v00 = m00*m00 + m01*m01 + m02*m02;
                float v01 = m00*m10 + m01*m11 + m02*m12;
                float v02 = m00*m20 + m01*m21 + m02*m22;
                float v11 = m10*m10 + m11*m11 + m12*m12;
                float v12 = m10*m20 + m11*m21 + m12*m22;
                float v22 = m20*m20 + m21*m21 + m22*m22;

                float rz = 1.0f / cz_p;
                float rz2 = rz * rz;
                float xr = cx_p * rz, yr = cy_p * rz;
                if (xr < -lim_xn) xr = -lim_xn;
                if (xr >  lim_xp) xr =  lim_xp;
                if (yr < -lim_yn) yr = -lim_yn;
                if (yr >  lim_yp) yr =  lim_yp;
                float tx = cz_p * xr, ty = cz_p * yr;
                float j00 = fx * rz, j02 = -fx * tx * rz2;
                float j11 = fy * rz, j12 = -fy * ty * rz2;

                float c00 = j00*(j00*v00 + j02*v02) + j02*(j00*v02 + j02*v22);
                float c01 = j00*(j11*v01 + j12*v02) + j02*(j11*v12 + j12*v22);
                float c11 = j11*(j11*v11 + j12*v12) + j12*(j11*v12 + j12*v22);
                float det_orig = c00*c11 - c01*c01;
                c00 += eps2d; c11 += eps2d;
                float det_blur = c00*c11 - c01*c01;
                if (det_blur <= 0.0f) {
                    arr_valid[i] = 0;
                    vIn1.SetValue(i, 1.0f); vIn2.SetValue(i, 1.0f); vIn3.SetValue(i, 1.0f);
                    continue;
                }
                arr_valid[i] = 1;
                arr_c00[i] = c00; arr_c01[i] = c01; arr_c11[i] = c11;
                arr_detb[i] = det_blur;
                arr_m2x[i] = fx * cx_p * rz + cx;
                arr_m2y[i] = fy * cy_p * rz + cy;
                float comp_sq = det_orig / det_blur;
                if (comp_sq < 0.000025f) comp_sq = 0.000025f;
                vIn1.SetValue(i, comp_sq);
                vIn2.SetValue(i, (c00 > 0.0f) ? c00 : 0.0f);
                vIn3.SetValue(i, (c11 > 0.0f) ? c11 : 0.0f);
            }
            for (int32_t i = cnt; i < TILE_N; ++i) {
                vIn1.SetValue(i, 1.0f); vIn2.SetValue(i, 1.0f); vIn3.SetValue(i, 1.0f);
            }
            PipeBarrier<PIPE_ALL>();

            // Step C: batch vector Sqrt for compensation, sqrt(c00), sqrt(c11)
            Sqrt(vOut1, vIn1, TILE_N);
            Sqrt(vOut2, vIn2, TILE_N);
            Sqrt(vOut3, vIn3, TILE_N);
            PipeBarrier<PIPE_ALL>();

            // Step D: frustum cull and pack outputs
            for (int32_t i = 0; i < cnt; ++i) {
                bool ok = (arr_valid[i] != 0);
                float rx = 0.0f, ry = 0.0f;
                if (ok) {
                    rx = ceil_f32(3.33f * vOut2.GetValue(i));
                    ry = ceil_f32(3.33f * vOut3.GetValue(i));
                    if ((rx <= radClip && ry <= radClip) ||
                        arr_m2x[i] + rx <= 0.0f || arr_m2x[i] - rx >= static_cast<float>(W) ||
                        arr_m2y[i] + ry <= 0.0f || arr_m2y[i] - ry >= static_cast<float>(H)) {
                        ok = false;
                    }
                }
                if (ok) {
                    float inv_det = 1.0f / arr_detb[i];
                    radiiL.SetValue(i*2+0, static_cast<int32_t>(rx));
                    radiiL.SetValue(i*2+1, static_cast<int32_t>(ry));
                    m2dL.SetValue(i*2+0, arr_m2x[i]);
                    m2dL.SetValue(i*2+1, arr_m2y[i]);
                    depL.SetValue(i, arr_cz[i]);
                    conL.SetValue(i*3+0, arr_c11[i] * inv_det);
                    conL.SetValue(i*3+1, -arr_c01[i] * inv_det);
                    conL.SetValue(i*3+2, arr_c00[i] * inv_det);
                    cmpL.SetValue(i, vOut1.GetValue(i));
                } else {
                    radiiL.SetValue(i*2+0, 0); radiiL.SetValue(i*2+1, 0);
                    m2dL.SetValue(i*2+0, 0.0f); m2dL.SetValue(i*2+1, 0.0f);
                    depL.SetValue(i, 0.0f);
                    conL.SetValue(i*3+0, 0.0f); conL.SetValue(i*3+1, 0.0f); conL.SetValue(i*3+2, 0.0f);
                    cmpL.SetValue(i, 0.0f);
                }
            }
            PipeBarrier<PIPE_ALL>();

            int64_t gOff = cid * N + start;
            if (cnt == TILE_N) {
                DataCopy(radiiGm[gOff * 2], radiiL, TILE_N * 2);
                DataCopy(m2dGm[gOff * 2], m2dL, TILE_N * 2);
                DataCopy(depGm[gOff], depL, TILE_N);
                DataCopy(conGm[gOff * 3], conL, TILE_N * 3);
                DataCopy(cmpGm[gOff], cmpL, TILE_N);
            } else {
                DataCopyExtParams p1{1, static_cast<uint32_t>(cnt * sizeof(float)), 0, 0, 0};
                DataCopyExtParams p2{1, static_cast<uint32_t>(cnt * 2 * sizeof(float)), 0, 0, 0};
                DataCopyExtParams p3{1, static_cast<uint32_t>(cnt * 3 * sizeof(float)), 0, 0, 0};
                DataCopyPad(radiiGm[gOff * 2], radiiL, p2);
                DataCopyPad(m2dGm[gOff * 2], m2dL, p2);
                DataCopyPad(depGm[gOff], depL, p1);
                DataCopyPad(conGm[gOff * 3], conL, p3);
                DataCopyPad(cmpGm[gOff], cmpL, p1);
            }
            PipeBarrier<PIPE_ALL>();
        }
    }

private:
    TPipe pipe;
    TBuf<TPosition::VECCALC> meansBuf, quatsBuf, scalesBuf, viewBuf, kBuf;
    TBuf<TPosition::VECCALC> radiiBuf, m2dBuf, depBuf, conBuf, cmpBuf;
    TBuf<TPosition::VECCALC> vIn0Buf, vOut0Buf, vIn1Buf, vOut1Buf, vIn2Buf, vOut2Buf, vIn3Buf, vOut3Buf, vTmpBuf;
    GlobalTensor<float> meansGm, quatsGm, scalesGm, viewGm, kGm, m2dGm, depGm, conGm, cmpGm;
    GlobalTensor<int32_t> radiiGm;
    int64_t C, N;
    int32_t W, H;
    float eps2d, nearP, farP, radClip;
};

extern "C" __global__ __aicore__ void gsplat_proj_2d_cov_kernel(
    GM_ADDR means, GM_ADDR quats, GM_ADDR scales, GM_ADDR viewmats, GM_ADDR Ks,
    GM_ADDR radii, GM_ADDR means2d, GM_ADDR depths, GM_ADDR conics, GM_ADDR comps,
    int64_t C, int64_t N, int32_t W, int32_t H,
    float eps2d, float near_p, float far_p, float radius_clip) {
    GsplatProjEwaOracle op;
    op.Init(means, quats, scales, viewmats, Ks, radii, means2d, depths, conics, comps,
            C, N, W, H, eps2d, near_p, far_p, radius_clip);
    op.Process();
}

void launch_gsplat_proj_2d_cov(
    uint32_t blockDim, void* stream,
    void* means, void* quats, void* scales, void* viewmats, void* Ks,
    void* radii, void* means2d, void* depths, void* conics, void* comps,
    int64_t C, int64_t N, int32_t W, int32_t H,
    float eps2d, float near_p, float far_p, float radius_clip) {
    gsplat_proj_2d_cov_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(means), reinterpret_cast<uint8_t*>(quats),
        reinterpret_cast<uint8_t*>(scales), reinterpret_cast<uint8_t*>(viewmats),
        reinterpret_cast<uint8_t*>(Ks), reinterpret_cast<uint8_t*>(radii),
        reinterpret_cast<uint8_t*>(means2d), reinterpret_cast<uint8_t*>(depths),
        reinterpret_cast<uint8_t*>(conics), reinterpret_cast<uint8_t*>(comps),
        C, N, W, H, eps2d, near_p, far_p, radius_clip);
}

KERNEL_EOF

cat << 'SOL_EOF' > solution.py
import torch
import torch_npu
import c2a_ext

def gsplat_proj_2d_cov(
    means: torch.Tensor,
    quats: torch.Tensor,
    scales: torch.Tensor,
    viewmats: torch.Tensor,
    Ks: torch.Tensor,
    image_width: int,
    image_height: int,
    eps2d: float = 0.3,
    near_plane: float = 0.01,
    far_plane: float = 1e10,
    radius_clip: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return c2a_ext.gsplat_proj_2d_cov(
        means.contiguous(), quats.contiguous(), scales.contiguous(),
        viewmats.contiguous(), Ks.contiguous(),
        int(image_width), int(image_height),
        float(eps2d), float(near_plane), float(far_plane), float(radius_clip),
    )

SOL_EOF

bash build.sh
python3 dev_bench.py
