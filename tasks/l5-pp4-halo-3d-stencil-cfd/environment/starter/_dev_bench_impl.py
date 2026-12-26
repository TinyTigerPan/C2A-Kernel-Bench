import math, os, time
import torch, torch_npu
import torch.nn.functional as F
import torch.distributed as dist
import torch.multiprocessing as mp
from solution import pp4_halo_3d_stencil_cfd

HBM_PEAK_BPS = 1.6e12
HCCS_PEAK_BPS = 196.0e9

def ref_exact_fp32(u_local, weights, group=None):
    NZ, NY, NX = u_local.shape
    world = dist.get_world_size(group)
    rank = dist.get_rank(group)
    dev = u_local.device
    halo_lo = torch.empty((NY, NX), dtype=u_local.dtype, device=dev)
    halo_hi = torch.empty((NY, NX), dtype=u_local.dtype, device=dev)
    if world > 1:
        prev_r = (rank - 1) % world
        next_r = (rank + 1) % world
        prev_g = prev_r if group is None else dist.get_global_rank(group, prev_r)
        next_g = next_r if group is None else dist.get_global_rank(group, next_r)
        send_top = u_local[0].contiguous()
        send_bot = u_local[NZ - 1].contiguous()
        ops = [
            dist.P2POp(dist.isend, send_top, prev_g, group=group),
            dist.P2POp(dist.irecv, halo_hi, next_g, group=group),
            dist.P2POp(dist.isend, send_bot, next_g, group=group),
            dist.P2POp(dist.irecv, halo_lo, prev_g, group=group),
        ]
        for req in dist.batch_isend_irecv(ops):
            req.wait()
    else:
        halo_lo.copy_(u_local[NZ - 1])
        halo_hi.copy_(u_local[0])

    u_z = torch.cat([halo_lo.unsqueeze(0), u_local, halo_hi.unsqueeze(0)], dim=0)
    u_zy = torch.cat([u_z[:, -1:, :], u_z, u_z[:, :1, :]], dim=1)
    u_pad = torch.cat([u_zy[:, :, -1:], u_zy, u_zy[:, :, :1]], dim=2)
    w_cpu = weights.detach().cpu().tolist()
    out = torch.zeros_like(u_local)
    for dz in range(3):
        for dy in range(3):
            for dx in range(3):
                out = out + w_cpu[dz][dy][dx] * u_pad[dz:dz + NZ, dy:dy + NY, dx:dx + NX]
    return out

def ref_eager(u_local, weights, group=None):
    NZ, NY, NX = u_local.shape
    world = dist.get_world_size(group)
    rank = dist.get_rank(group)
    dev = u_local.device
    halo_lo = torch.empty((NY, NX), dtype=u_local.dtype, device=dev)
    halo_hi = torch.empty((NY, NX), dtype=u_local.dtype, device=dev)
    if world > 1:
        prev_r = (rank - 1) % world
        next_r = (rank + 1) % world
        prev_g = prev_r if group is None else dist.get_global_rank(group, prev_r)
        next_g = next_r if group is None else dist.get_global_rank(group, next_r)
        send_top = u_local[0].contiguous()
        send_bot = u_local[NZ - 1].contiguous()
        ops = [
            dist.P2POp(dist.isend, send_top, prev_g, group=group),
            dist.P2POp(dist.irecv, halo_hi, next_g, group=group),
            dist.P2POp(dist.isend, send_bot, next_g, group=group),
            dist.P2POp(dist.irecv, halo_lo, prev_g, group=group),
        ]
        for req in dist.batch_isend_irecv(ops):
            req.wait()
    else:
        halo_lo.copy_(u_local[NZ - 1])
        halo_hi.copy_(u_local[0])

    u_z = torch.cat([halo_lo.unsqueeze(0), u_local, halo_hi.unsqueeze(0)], dim=0)
    u_zy = torch.cat([u_z[:, -1:, :], u_z, u_z[:, :1, :]], dim=1)
    u_pad = torch.cat([u_zy[:, :, -1:], u_zy, u_zy[:, :, :1]], dim=2)
    return F.conv3d(u_pad.unsqueeze(0).unsqueeze(0), weights.view(1, 1, 3, 3, 3)).squeeze(0).squeeze(0)

def roofline_us(NZ, NY, NX):
    comm_bytes = 2.0 * (NY * NX * 4.0)
    hbm_bytes = (2.0 * NZ * NY * NX + 2.0 * NY * NX + 27.0) * 4.0
    return max(comm_bytes / HCCS_PEAK_BPS, hbm_bytes / HBM_PEAK_BPS) * 1e6

def worker(rank, world):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = "29751"
    torch.npu.set_device(rank)
    dist.init_process_group("hccl", rank=rank, world_size=world)
    dev = torch.device(f"npu:{rank}")

    cases = [
        ("cfd_16x64x64",   16, 64, 64),
        ("cfd_24x96x96",   24, 96, 96),
        ("cfd_32x128x128", 32, 128, 128),
    ]
    sps, haps = [], []
    for idx, (name, NZ, NY, NX) in enumerate(cases):
        torch.manual_seed(11000 + idx * 10 + rank)
        u_loc = torch.randn(NZ, NY, NX, dtype=torch.float32, device=dev) * 0.5
        torch.manual_seed(11099 + idx)
        w = torch.randn(3, 3, 3, dtype=torch.float32, device=dev) * 0.05
        w[1, 1, 1] += 0.5

        y_ref = ref_exact_fp32(u_loc, w)
        y_op = pp4_halo_3d_stencil_cfd(u_loc, w)
        torch.npu.synchronize()
        diff = (y_op - y_ref).abs().max().item()
        ok_loc = 1 if torch.allclose(y_op, y_ref, atol=1e-4, rtol=1e-4) else 0
        ok_t = torch.tensor([ok_loc], dtype=torch.int32, device=dev)
        dist.all_reduce(ok_t, op=dist.ReduceOp.MIN)
        ok_all = (ok_t.item() == 1)

        def bench(fn, warmup=6, iters=25):
            for _ in range(warmup): fn()
            torch.npu.synchronize()
            dist.barrier()
            t0 = time.perf_counter()
            for _ in range(iters): fn()
            torch.npu.synchronize()
            return (time.perf_counter() - t0) / iters * 1e6

        t_op = bench(lambda: pp4_halo_3d_stencil_cfd(u_loc, w))
        t_eg = bench(lambda: ref_eager(u_loc, w))
        if rank == 0:
            roof = roofline_us(NZ, NY, NX)
            sp = t_eg / t_op
            hap = min(100.0, roof / t_op * 100.0)
            sps.append(sp); haps.append(hap)
            print(f"[DEV] {name:18s} | ok={ok_all} diff={diff:.2e} | op={t_op:7.1f}us eager={t_eg:7.1f}us | {sp:5.2f}x | HAP={hap:5.1f}% (roof={roof:.1f}us)")
    if rank == 0:
        print(f"[DEV] Geomean speedup={math.exp(sum(math.log(x) for x in sps)/len(sps)):.3f}x | Geomean HAP={math.exp(sum(math.log(max(x,1e-6)) for x in haps)/len(haps)):.1f}%")
    dist.destroy_process_group()

if __name__ == "__main__":
    mp.spawn(worker, args=(4,), nprocs=4, join=True)
