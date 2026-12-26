import math, os, time
import torch, torch_npu
import torch.distributed as dist
import torch.multiprocessing as mp
from solution import dcp_context_parallel_lse

HBM_PEAK_BPS = 1.6e12
HCCS_PEAK_BPS = 196.0e9

def ref_eager(local_out, local_lse, group=None):
    world = dist.get_world_size(group)
    all_out = torch.empty((world,) + tuple(local_out.shape), dtype=local_out.dtype, device=local_out.device)
    all_lse = torch.empty((world,) + tuple(local_lse.shape), dtype=local_lse.dtype, device=local_lse.device)
    dist.all_gather_into_tensor(all_out, local_out, group=group)
    dist.all_gather_into_tensor(all_lse, local_lse, group=group)
    valid = all_lse > -1e30
    any_valid = valid.any(dim=0)
    safe_lse = torch.where(valid, all_lse, torch.full_like(all_lse, -1e30))
    lse_max = safe_lse.max(dim=0).values
    w = torch.where(valid, torch.exp(safe_lse - lse_max.unsqueeze(0)), torch.zeros_like(all_lse))
    sum_w = w.sum(dim=0)
    merged_lse = torch.where(any_valid, lse_max + torch.log(sum_w.clamp_min(1e-38)), torch.full_like(lse_max, float("-inf")))
    norm_w = torch.where(any_valid.unsqueeze(0), w / sum_w.clamp_min(1e-38).unsqueeze(0), torch.zeros_like(w))
    merged_out = (all_out.float() * norm_w.unsqueeze(-1)).sum(dim=0).to(torch.bfloat16)
    return merged_out, merged_lse

def roofline_us(B, H, S, D, world=4):
    nrows = B * H * S
    per_rank_bytes = nrows * D * 2.0 + nrows * 4.0
    comm_bytes = (world - 1.0) * per_rank_bytes
    hbm_bytes = world * per_rank_bytes + per_rank_bytes
    return max(comm_bytes / HCCS_PEAK_BPS, hbm_bytes / HBM_PEAK_BPS) * 1e6

def worker(rank, world):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = "29671"
    torch.npu.set_device(rank)
    dist.init_process_group("hccl", rank=rank, world_size=world)
    dev = torch.device(f"npu:{rank}")

    cases = [
        ("decode_b16_h32_s64_d128",  16, 32,   64, 128),
        ("prefill_b2_h32_s512_d128",  2, 32,  512, 128),
        ("prefill_b2_h32_s2048_d128", 2, 32, 2048, 128),
    ]
    sps, haps = [], []
    for idx, (name, B, H, S, D) in enumerate(cases):
        torch.manual_seed(1000 + idx * 10 + rank)
        local_out = torch.randn(B, H, S, D, dtype=torch.bfloat16, device=dev)
        local_lse = torch.randn(B, H, S, dtype=torch.float32, device=dev) * 2.0 + 1.0

        o_ref, l_ref = ref_eager(local_out, local_lse)
        o_op, l_op = dcp_context_parallel_lse(local_out, local_lse)
        torch.npu.synchronize()
        do = (o_op.float() - o_ref.float()).abs().max().item()
        dl = (l_op - l_ref).abs().max().item()
        ok_loc = 1 if (torch.allclose(o_op.float(), o_ref.float(), atol=2e-2, rtol=2e-2) and
                       torch.allclose(l_op, l_ref, atol=1e-3, rtol=1e-3)) else 0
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

        t_op = bench(lambda: dcp_context_parallel_lse(local_out, local_lse))
        t_eg = bench(lambda: ref_eager(local_out, local_lse))
        if rank == 0:
            roof = roofline_us(B, H, S, D, world)
            sp = t_eg / t_op
            hap = min(100.0, roof / t_op * 100.0)
            sps.append(sp); haps.append(hap)
            print(f"[DEV] {name:26s} | ok={ok_all} do={do:.2e} dl={dl:.2e} | op={t_op:7.1f}us eager={t_eg:7.1f}us | {sp:5.2f}x | HAP={hap:5.1f}% (roof={roof:.1f}us)")
    if rank == 0:
        print(f"[DEV] Geomean speedup={math.exp(sum(math.log(x) for x in sps)/len(sps)):.3f}x | Geomean HAP={math.exp(sum(math.log(max(x,1e-6)) for x in haps)/len(haps)):.1f}%")
    dist.destroy_process_group()

if __name__ == "__main__":
    mp.spawn(worker, args=(4,), nprocs=4, join=True)
