import math, os, time
import torch, torch_npu
import torch.distributed as dist
import torch.multiprocessing as mp
from solution import tp4_fused_moe_ar_norm

HBM_PEAK_BPS = 1.6e12
HCCS_PEAK_BPS = 196.0e9

def ref_eager(expert_partial, topk_weights, residual, gamma, eps=1e-6, group=None):
    M, K, H = expert_partial.shape
    if M == 0:
        return torch.empty((0, H), dtype=residual.dtype, device=residual.device), torch.empty((0, H), dtype=residual.dtype, device=residual.device)
    local_sum = (expert_partial.float() * topk_weights.unsqueeze(-1)).sum(dim=1).to(torch.bfloat16)
    dist.all_reduce(local_sum, op=dist.ReduceOp.SUM, group=group)
    upd = local_sum.float() + residual.float()
    updated_res = upd.to(torch.bfloat16)
    rstd = torch.rsqrt(upd.pow(2).mean(dim=-1, keepdim=True) + eps)
    norm_out = (upd * rstd * gamma.float()).to(torch.bfloat16)
    return norm_out, updated_res

def roofline_us(M, K, H, world=4):
    comm_bytes = 2.0 * ((world - 1.0) / world) * (M * H * 2.0)
    hbm_bytes = (M * K * H * 2.0) + (M * K * 4.0) + (3.0 * M * H * 2.0) + (H * 2.0)
    return max(comm_bytes / HCCS_PEAK_BPS, hbm_bytes / HBM_PEAK_BPS) * 1e6

def worker(rank, world):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = "29731"
    torch.npu.set_device(rank)
    dist.init_process_group("hccl", rank=rank, world_size=world)
    dev = torch.device(f"npu:{rank}")

    cases = [
        ("decode_128_k8_h4096",   128, 8, 4096),
        ("prefill_512_k8_h7168",  512, 8, 7168),
        ("prefill_1024_k4_h7168", 1024, 4, 7168),
    ]
    sps, haps = [], []
    for idx, (name, M, K, H) in enumerate(cases):
        torch.manual_seed(10800 + idx * 10 + rank)
        ep = torch.randn(M, K, H, dtype=torch.bfloat16, device=dev) * 0.25
        tw = torch.softmax(torch.randn(M, K, dtype=torch.float32, device=dev), dim=-1)
        res = torch.randn(M, H, dtype=torch.bfloat16, device=dev) * 0.5
        gam = torch.randn(H, dtype=torch.bfloat16, device=dev) * 0.2 + 1.0

        n_ref, r_ref = ref_eager(ep, tw, res, gam, 1e-6)
        n_op, r_op = tp4_fused_moe_ar_norm(ep, tw, res, gam, 1e-6)
        torch.npu.synchronize()
        d1 = (n_op.float() - n_ref.float()).abs().max().item()
        d2 = (r_op.float() - r_ref.float()).abs().max().item()
        ok_loc = 1 if (torch.allclose(n_op.float(), n_ref.float(), atol=5e-2, rtol=5e-2) and torch.allclose(r_op.float(), r_ref.float(), atol=5e-2, rtol=5e-2)) else 0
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

        t_op = bench(lambda: tp4_fused_moe_ar_norm(ep, tw, res, gam, 1e-6))
        t_eg = bench(lambda: ref_eager(ep, tw, res, gam, 1e-6))
        if rank == 0:
            roof = roofline_us(M, K, H, world)
            sp = t_eg / t_op
            hap = min(100.0, roof / t_op * 100.0)
            sps.append(sp); haps.append(hap)
            print(f"[DEV] {name:24s} | ok={ok_all} diff=({d1:.2e},{d2:.2e}) | op={t_op:7.1f}us eager={t_eg:7.1f}us | {sp:5.2f}x | HAP={hap:5.1f}% (roof={roof:.1f}us)")
    if rank == 0:
        print(f"[DEV] Geomean speedup={math.exp(sum(math.log(x) for x in sps)/len(sps)):.3f}x | Geomean HAP={math.exp(sum(math.log(max(x,1e-6)) for x in haps)/len(haps)):.1f}%")
    dist.destroy_process_group()

if __name__ == "__main__":
    mp.spawn(worker, args=(4,), nprocs=4, join=True)
