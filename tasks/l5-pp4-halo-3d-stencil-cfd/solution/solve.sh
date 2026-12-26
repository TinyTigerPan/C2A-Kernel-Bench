#!/usr/bin/env bash
set -euo pipefail
cd /workspace

cat << 'KERNEL_EOF' > csrc/kernel.cpp
#include "kernel_operator.h"
#include <cstdint>

using namespace AscendC;

constexpr int32_t MAX_X = 256;

class Stencil3D27PtOracle {
public:
    __aicore__ inline void Init(
        GM_ADDR u_local, GM_ADDR halo_lo, GM_ADDR halo_hi, GM_ADDR weights, GM_ADDR u_next,
        int64_t NZ, int64_t NY, int64_t NX, int64_t z_start, int64_t z_end) {
        uLocGm.SetGlobalBuffer((__gm__ float*)u_local, NZ * NY * NX);
        hLoGm.SetGlobalBuffer((__gm__ float*)halo_lo, NY * NX);
        hHiGm.SetGlobalBuffer((__gm__ float*)halo_hi, NY * NX);
        wGm.SetGlobalBuffer((__gm__ float*)weights, 27);
        outGm.SetGlobalBuffer((__gm__ float*)u_next, NZ * NY * NX);
        this->NZ = NZ;
        this->NY = NY;
        this->NX = NX;
        this->zStart = z_start;
        this->zEnd = z_end;

        pipe.InitBuffer(wBuf, 32 * sizeof(float));
        pipe.InitBuffer(cBuf, MAX_X * sizeof(float));
        pipe.InitBuffer(lBuf, MAX_X * sizeof(float));
        pipe.InitBuffer(rBuf, MAX_X * sizeof(float));
        pipe.InitBuffer(accBuf, MAX_X * sizeof(float));
    }

    __aicore__ inline void LoadRowShifted(
        GlobalTensor<float>& planeGm, int64_t rowOff, int64_t nx, int64_t nxAligned,
        LocalTensor<float>& cUb, LocalTensor<float>& lUb, LocalTensor<float>& rUb) {
        Duplicate(cUb, 0.0f, nxAligned);
        Duplicate(lUb, 0.0f, nxAligned);
        Duplicate(rUb, 0.0f, nxAligned);
        PipeBarrier<PIPE_ALL>();
        DataCopyExtParams cCp{1, static_cast<uint32_t>(nx * sizeof(float)), 0, 0, 0};
        DataCopyPadExtParams<float> cPp{false, 0, 0, 0.0f};
        DataCopyPad(cUb, planeGm[rowOff], cCp, cPp);

        if (nx > 1) {
            DataCopyExtParams lCp{1, static_cast<uint32_t>((nx - 1) * sizeof(float)), 0, 0, 0};
            DataCopyPadExtParams<float> lPp{true, 1, 0, 0.0f};
            DataCopyPad(lUb, planeGm[rowOff], lCp, lPp);

            DataCopyExtParams rCp{1, static_cast<uint32_t>((nx - 1) * sizeof(float)), 0, 0, 0};
            DataCopyPadExtParams<float> rPp{false, 0, 0, 0.0f};
            DataCopyPad(rUb, planeGm[rowOff + 1], rCp, rPp);
            PipeBarrier<PIPE_ALL>();
            lUb.SetValue(0, cUb.GetValue(nx - 1));
            rUb.SetValue(nx - 1, cUb.GetValue(0));
            PipeBarrier<PIPE_ALL>();
        } else {
            PipeBarrier<PIPE_ALL>();
            float v0 = cUb.GetValue(0);
            lUb.SetValue(0, v0);
            rUb.SetValue(0, v0);
            PipeBarrier<PIPE_ALL>();
        }
    }

    __aicore__ inline void Process() {
        int64_t cid = GetBlockIdx();
        int64_t cnum = GetBlockNum();
        int64_t nzCount = zEnd - zStart;
        if (nzCount <= 0) return;
        int64_t totalRows = nzCount * NY;
        int64_t nxAligned = ((NX + 7) / 8) * 8;

        LocalTensor<float> wUb = wBuf.Get<float>();
        LocalTensor<float> cUb = cBuf.Get<float>();
        LocalTensor<float> lUb = lBuf.Get<float>();
        LocalTensor<float> rUb = rBuf.Get<float>();
        LocalTensor<float> acc = accBuf.Get<float>();

        DataCopyExtParams wCp{1, static_cast<uint32_t>(27 * sizeof(float)), 0, 0, 0};
        DataCopyPadExtParams<float> wPp{false, 0, 0, 0.0f};
        DataCopyPad(wUb, wGm[0], wCp, wPp);
        PipeBarrier<PIPE_ALL>();
        float w[27];
        for (int32_t i = 0; i < 27; ++i) w[i] = wUb.GetValue(i);

        DataCopyExtParams outCp{1, static_cast<uint32_t>(NX * sizeof(float)), 0, 0, 0};

        for (int64_t row = cid; row < totalRows; row += cnum) {
            int64_t z = zStart + row / NY;
            int64_t y = row % NY;
            Duplicate(acc, 0.0f, nxAligned);
            PipeBarrier<PIPE_V>();

            for (int32_t dz = -1; dz <= 1; ++dz) {
                int64_t zz = z + dz;
                for (int32_t dy = -1; dy <= 1; ++dy) {
                    int64_t yy = y + dy;
                    if (yy < 0) yy += NY;
                    if (yy >= NY) yy -= NY;

                    if (zz < 0) {
                        LoadRowShifted(hLoGm, yy * NX, NX, nxAligned, cUb, lUb, rUb);
                    } else if (zz >= NZ) {
                        LoadRowShifted(hHiGm, yy * NX, NX, nxAligned, cUb, lUb, rUb);
                    } else {
                        LoadRowShifted(uLocGm, (zz * NY + yy) * NX, NX, nxAligned, cUb, lUb, rUb);
                    }

                    int32_t wBase = (dz + 1) * 9 + (dy + 1) * 3;
                    Axpy(acc, lUb, w[wBase + 0], nxAligned);
                    PipeBarrier<PIPE_V>();
                    Axpy(acc, cUb, w[wBase + 1], nxAligned);
                    PipeBarrier<PIPE_V>();
                    Axpy(acc, rUb, w[wBase + 2], nxAligned);
                    PipeBarrier<PIPE_V>();
                }
            }
            PipeBarrier<PIPE_ALL>();
            DataCopyPad(outGm[(z * NY + y) * NX], acc, outCp);
            PipeBarrier<PIPE_ALL>();
        }
    }
private:
    TPipe pipe;
    TBuf<TPosition::VECCALC> wBuf, cBuf, lBuf, rBuf, accBuf;
    GlobalTensor<float> uLocGm, hLoGm, hHiGm, wGm, outGm;
    int64_t NZ, NY, NX, zStart, zEnd;
};

extern "C" __global__ __aicore__ void stencil3d_27pt_kernel(
    GM_ADDR u_local, GM_ADDR halo_lo, GM_ADDR halo_hi, GM_ADDR weights, GM_ADDR u_next,
    int64_t NZ, int64_t NY, int64_t NX, int64_t z_start, int64_t z_end) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    Stencil3D27PtOracle op;
    op.Init(u_local, halo_lo, halo_hi, weights, u_next, NZ, NY, NX, z_start, z_end);
    op.Process();
}

void launch_stencil3d_27pt(uint32_t blockDim, void* stream,
                           void* u_local, void* halo_lo, void* halo_hi, void* weights, void* u_next,
                           int64_t NZ, int64_t NY, int64_t NX, int64_t z_start, int64_t z_end) {
    stencil3d_27pt_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(u_local), reinterpret_cast<uint8_t*>(halo_lo),
        reinterpret_cast<uint8_t*>(halo_hi), reinterpret_cast<uint8_t*>(weights),
        reinterpret_cast<uint8_t*>(u_next), NZ, NY, NX, z_start, z_end);
}
KERNEL_EOF

cat << 'BIND_EOF' > csrc/binding.cpp
#include <pybind11/pybind11.h>
#include <torch/extension.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include <cstdint>

void launch_stencil3d_27pt(uint32_t blockDim, void* stream,
                           void* u_local, void* halo_lo, void* halo_hi, void* weights, void* u_next,
                           int64_t NZ, int64_t NY, int64_t NX, int64_t z_start, int64_t z_end);

void stencil3d_27pt_op(
    torch::Tensor u_local, torch::Tensor halo_lo, torch::Tensor halo_hi,
    torch::Tensor weights, torch::Tensor u_next, int64_t z_start, int64_t z_end) {
    int64_t NZ = u_local.size(0);
    int64_t NY = u_local.size(1);
    int64_t NX = u_local.size(2);
    if (z_end <= z_start) return;
    auto stream = c10_npu::getCurrentNPUStream().stream();
    int64_t totalRows = (z_end - z_start) * NY;
    uint32_t blockDim = static_cast<uint32_t>(std::min<int64_t>(totalRows, 40));
    launch_stencil3d_27pt(blockDim, stream,
                          u_local.data_ptr(), halo_lo.data_ptr(), halo_hi.data_ptr(),
                          weights.data_ptr(), u_next.data_ptr(),
                          NZ, NY, NX, z_start, z_end);
}

PYBIND11_MODULE(c2a_ext, m) {
    m.def("stencil3d_27pt", &stencil3d_27pt_op, "3D 27-Point Periodic Stencil");
}
BIND_EOF

cat << 'SOL_EOF' > solution.py
import torch
import torch_npu  # noqa: F401
import torch.distributed as dist
import c2a_ext

def pp4_halo_3d_stencil_cfd(
    u_local: torch.Tensor,
    weights: torch.Tensor,
    group=None,
) -> torch.Tensor:
    u_c = u_local.contiguous()
    w_c = weights.contiguous()
    NZ, NY, NX = u_c.shape
    world = dist.get_world_size(group)
    rank = dist.get_rank(group)
    dev = u_c.device

    u_next = torch.empty_like(u_c)
    halo_lo = torch.empty((NY, NX), dtype=u_c.dtype, device=dev)
    halo_hi = torch.empty((NY, NX), dtype=u_c.dtype, device=dev)

    if world > 1:
        prev_r = (rank - 1) % world
        next_r = (rank + 1) % world
        prev_g = prev_r if group is None else dist.get_global_rank(group, prev_r)
        next_g = next_r if group is None else dist.get_global_rank(group, next_r)
        send_top = u_c[0].contiguous()
        send_bot = u_c[NZ - 1].contiguous()
        ops = [
            dist.P2POp(dist.isend, send_top, prev_g, group=group),
            dist.P2POp(dist.irecv, halo_hi, next_g, group=group),
            dist.P2POp(dist.isend, send_bot, next_g, group=group),
            dist.P2POp(dist.irecv, halo_lo, prev_g, group=group),
        ]
        reqs = dist.batch_isend_irecv(ops)
        # Overlap interior compute (z = 1..NZ-2) while Z-halos transfer over HCCS
        if NZ > 2:
            c2a_ext.stencil3d_27pt(u_c, halo_lo, halo_hi, w_c, u_next, 1, NZ - 1)
        for req in reqs:
            req.wait()
        # Compute boundary Z-planes once halos arrive
        c2a_ext.stencil3d_27pt(u_c, halo_lo, halo_hi, w_c, u_next, 0, 1)
        if NZ > 1:
            c2a_ext.stencil3d_27pt(u_c, halo_lo, halo_hi, w_c, u_next, NZ - 1, NZ)
    else:
        halo_lo.copy_(u_c[NZ - 1])
        halo_hi.copy_(u_c[0])
        c2a_ext.stencil3d_27pt(u_c, halo_lo, halo_hi, w_c, u_next, 0, NZ)

    return u_next
SOL_EOF

bash build.sh
