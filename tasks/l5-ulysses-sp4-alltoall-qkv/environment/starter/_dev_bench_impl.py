import math, os, time
import torch, torch_npu
import torch.distributed as dist
import torch.multiprocessing as mp
from solution import ulysses_sp4_alltoall_qkv

HBM_PEAK_BPS = 1.6e12
HCCS_PEAK_BPS = 196.0e9

def ref_eager(x_local, cos, sin, group=None):
    world = dist.get_world_size(group)
    B, S_loc, H_tot, D = x_local.shape
    H_loc = H_tot // world
    send_buf = x_local.view(B, S_loc, world, H_loc, D).permute(2, 0, 1, 3, 4).contiguous()
    recv_buf = torch.empty_like(send_buf)
    dist.all_to_all_single(recv_buf, send_buf, group=group)
    y = recv_buf.permute(1, 0, 2, 3, 4).contiguous().view(B, world * S_loc, H_loc, D)
    yf = y.float()
    x0, x1 = yf[..., : D // 2], yf[..., D // 2 :]
    c = cos.view(1, world * S_loc, 1, D // 2)
    s = sin.view(1, world * S_loc, 1, D // 2)
    y0 = x0 * c - x1 * s
    y1 = x0 * s + x1 * c
    return torch.cat([y0, y1], dim=-1).to(torch.bfloat16)

def roofline_us(B, S_loc, H_tot, D, world=4):
    tensor_bytes = B * S_loc * H_tot * D * 2.0
    comm_bytes = (world - 1.0) / world * tensor_bytes
    hbm_bytes = 2.0 * tensor_bytes + world * S_loc * D * 4.0
    return max(comm_bytes / HCCS_PEAK_BPS, hbm_bytes / HBM_PEAK_BPS) * 1e6

def worker(rank, world):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = "29681"
    torch.npu.set_device(rank)
    dist.init_process_group("hccl", rank=rank, world_size=world)
    dev = torch.device(f"npu:{rank}")

    cases = [
        ("sp4_b2_sloc128_h32_d128",  2,  128, 32, 128),
        ("sp4_b2_sloc512_h32_d128",  2,  512, 32, 128),
        ("sp4_b1_sloc1024_h32_d128", 1, 1024, 32, 128),
    ]
    sps, haps = [], []
    for idx, (name, B, S_loc, H_tot, D) in enumerate(cases):
        torch.manual_seed(200 + idx)
        ang = torch.randn(world * S_loc, D // 2, dtype=torch.float32, device=dev)
        cos = torch.cos(ang).contiguous()
        sin = torch.sin(ang).contiguous()
        torch.manual_seed(2000 + idx * 10 + rank)
        x_local = torch.randn(B, S_loc, H_tot, D, dtype=torch.bfloat16, device=dev)

        y_ref = ref_eager(x_local, cos, sin)
        y_op = ulysses_sp4_alltoall_qkv(x_local, cos, sin)
        torch.npu.synchronize()
        dy = (y_op.float() - y_ref.float()).abs().max().item()
        ok_loc = 1 if torch.allclose(y_op.float(), y_ref.float(), atol=2e-2, rtol=2e-2) else 0
        ok_t = torch.tensor([ok_loc], dtype=torch.int32, device=dev)
        dist.all_reduce(ok_t, op=dist.ReduceOp.MIN)
        ok_all = (ok_t.item() == 1)

        def bench(fn, warmup=5, iters=20):
            for _ in range(warmup): fn()
            torch.npu.synchronize()
            dist.barrier()
            t0 = time.perf_counter()
            for _ in range(iters): fn()
            torch.npu.synchronize()
            return (time.perf_counter() - t0) / iters * 1e6

        t_op = bench(lambda: ulysses_sp4_alltoall_qkv(x_local, cos, sin))
        t_eg = bench(lambda: ref_eager(x_local, cos, sin))
        if rank == 0:
            roof = roofline_us(B, S_loc, H_tot, D, world)
            sp = t_eg / t_op
            hap = min(100.0, roof / t_op * 100.0)
            sps.append(sp); haps.append(hap)
            print(f"[DEV] {name:26s} | ok={ok_all} dy={dy:.2e} | op={t_op:7.1f}us eager={t_eg:7.1f}us | {sp:5.2f}x | HAP={hap:5.1f}% (roof={roof:.1f}us)")
    if rank == 0:
        print(f"[DEV] Geomean speedup={math.exp(sum(math.log(x) for x in sps)/len(sps)):.3f}x | Geomean HAP={math.exp(sum(math.log(max(x,1e-6)) for x in haps)/len(haps)):.1f}%")
    dist.destroy_process_group()

if __name__ == "__main__":
    mp.spawn(worker, args=(4,), nprocs=4, join=True)
