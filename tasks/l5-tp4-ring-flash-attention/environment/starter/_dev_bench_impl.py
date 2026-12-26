import math, os, time
import torch, torch_npu
import torch.nn.functional as F
import torch.distributed as dist
import torch.multiprocessing as mp
from solution import tp4_ring_flash_attention

CUBE_PEAK_FLOPS = 313.0e12
HBM_PEAK_BPS = 1.6e12
HCCS_PEAK_BPS = 196.0e9

def ref_eager(q_local, k_local, v_local, sm_scale=None, group=None):
    world = dist.get_world_size(group)
    B, H, S_loc, D = q_local.shape
    if sm_scale is None:
        sm_scale = 1.0 / math.sqrt(D)
    k_all = torch.empty((world, B, H, S_loc, D), dtype=k_local.dtype, device=k_local.device)
    v_all = torch.empty((world, B, H, S_loc, D), dtype=v_local.dtype, device=v_local.device)
    dist.all_gather_into_tensor(k_all, k_local, group=group)
    dist.all_gather_into_tensor(v_all, v_local, group=group)
    k_full = k_all.permute(1, 2, 0, 3, 4).contiguous().view(B, H, world * S_loc, D)
    v_full = v_all.permute(1, 2, 0, 3, 4).contiguous().view(B, H, world * S_loc, D)
    scores = torch.matmul(q_local.float(), k_full.float().transpose(-1, -2)) * sm_scale
    probs = torch.softmax(scores, dim=-1)
    return torch.matmul(probs, v_full.float()).to(torch.bfloat16)

def roofline_us(B, H, S_loc, D, world=4):
    S_full = world * S_loc
    flops = 4.0 * B * H * S_loc * S_full * D
    comm_bytes = (world - 1.0) * 2.0 * (B * H * S_loc * D * 2.0)
    hbm_bytes = (2.0 * B * H * S_loc * D + 2.0 * B * H * S_full * D) * 2.0
    return max(flops / CUBE_PEAK_FLOPS, comm_bytes / HCCS_PEAK_BPS, hbm_bytes / HBM_PEAK_BPS) * 1e6

def worker(rank, world):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = "29711"
    torch.npu.set_device(rank)
    dist.init_process_group("hccl", rank=rank, world_size=world)
    dev = torch.device(f"npu:{rank}")

    cases = [
        ("ring_b2_h8_sloc128_d128",  2, 8, 128, 128),
        ("ring_b2_h8_sloc256_d128",  2, 8, 256, 128),
        ("ring_b1_h8_sloc512_d128",  1, 8, 512, 128),
    ]
    sps, haps = [], []
    for idx, (name, B, H, S_loc, D) in enumerate(cases):
        torch.manual_seed(5000 + idx * 10 + rank)
        q_local = torch.randn(B, H, S_loc, D, dtype=torch.bfloat16, device=dev) * 0.5
        k_local = torch.randn(B, H, S_loc, D, dtype=torch.bfloat16, device=dev) * 0.5
        v_local = torch.randn(B, H, S_loc, D, dtype=torch.bfloat16, device=dev) * 0.5
        sm_scale = 1.0 / math.sqrt(D)

        o_ref = ref_eager(q_local, k_local, v_local, sm_scale)
        o_op = tp4_ring_flash_attention(q_local, k_local, v_local, sm_scale)
        torch.npu.synchronize()
        do = (o_op.float() - o_ref.float()).abs().max().item()
        ok_loc = 1 if torch.allclose(o_op.float(), o_ref.float(), atol=2e-2, rtol=2e-2) else 0
        ok_t = torch.tensor([ok_loc], dtype=torch.int32, device=dev)
        dist.all_reduce(ok_t, op=dist.ReduceOp.MIN)
        ok_all = (ok_t.item() == 1)

        def bench(fn, warmup=4, iters=15):
            for _ in range(warmup): fn()
            torch.npu.synchronize()
            dist.barrier()
            t0 = time.perf_counter()
            for _ in range(iters): fn()
            torch.npu.synchronize()
            return (time.perf_counter() - t0) / iters * 1e6

        t_op = bench(lambda: tp4_ring_flash_attention(q_local, k_local, v_local, sm_scale))
        t_eg = bench(lambda: ref_eager(q_local, k_local, v_local, sm_scale))
        if rank == 0:
            roof = roofline_us(B, H, S_loc, D, world)
            sp = t_eg / t_op
            hap = min(100.0, roof / t_op * 100.0)
            sps.append(sp); haps.append(hap)
            print(f"[DEV] {name:26s} | ok={ok_all} do={do:.2e} | op={t_op:7.1f}us eager={t_eg:7.1f}us | {sp:5.2f}x | HAP={hap:5.1f}% (roof={roof:.1f}us)")
    if rank == 0:
        print(f"[DEV] Geomean speedup={math.exp(sum(math.log(x) for x in sps)/len(sps)):.3f}x | Geomean HAP={math.exp(sum(math.log(max(x,1e-6)) for x in haps)/len(haps)):.1f}%")
    dist.destroy_process_group()

if __name__ == "__main__":
    mp.spawn(worker, args=(4,), nprocs=4, join=True)
