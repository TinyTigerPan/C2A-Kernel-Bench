import math, os, time
import torch, torch_npu
import torch.distributed as dist
import torch.multiprocessing as mp
from solution import tp4_layernorm_allgather_quant

HBM_PEAK_BPS = 1.6e12
HCCS_PEAK_BPS = 196.0e9


def ref_eager(x_local, residual_local, weight, eps=1e-6, group=None):
    M_local, H = x_local.shape
    world = dist.get_world_size(group)
    dev = x_local.device
    if M_local == 0:
        return (
            torch.empty((0, H), dtype=torch.int8, device=dev),
            torch.empty((0,), dtype=torch.float32, device=dev),
            torch.empty((0, H), dtype=torch.bfloat16, device=dev),
        )
    x_res_local = (x_local.float() + residual_local.float()).to(torch.bfloat16)
    xf = x_res_local.float()
    inv_rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    y = xf * inv_rms * weight.float()
    scale_local = y.abs().amax(dim=-1).clamp(min=1e-6) / 127.0
    q_local = torch.round(y / scale_local.unsqueeze(-1)).clamp(-127.0, 127.0).to(torch.int8)
    q_full = torch.empty((world * M_local, H), dtype=torch.int8, device=dev)
    scale_full = torch.empty((world * M_local,), dtype=torch.float32, device=dev)
    dist.all_gather_into_tensor(q_full, q_local, group=group)
    dist.all_gather_into_tensor(scale_full, scale_local, group=group)
    return q_full, scale_full, x_res_local


def roofline_us(M_local, H, world=4):
    per_rank_ag_bytes = M_local * H * 1.0 + M_local * 4.0
    comm_bytes = (world - 1.0) * per_rank_ag_bytes
    hbm_bytes = (6.0 * M_local * H + 2.0 * H) + (world + 1.0) * per_rank_ag_bytes
    return max(comm_bytes / HCCS_PEAK_BPS, hbm_bytes / HBM_PEAK_BPS) * 1e6


def worker(rank, world):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = "29821"
    torch.npu.set_device(rank)
    dist.init_process_group("hccl", rank=rank, world_size=world)
    dev = torch.device(f"npu:{rank}")

    cases = [
        ("sp_small_m64_h4096",     64,   4096),
        ("sp_prefill_m512_h5120",  512,  5120),
        ("sp_prefill_m1024_h4096", 1024, 4096),
    ]
    sps, haps = [], []
    for idx, (name, M_loc, H) in enumerate(cases):
        torch.manual_seed(12100 + idx * 10 + rank)
        x = torch.randn((M_loc, H), dtype=torch.bfloat16, device=dev) * 0.5
        res = torch.randn((M_loc, H), dtype=torch.bfloat16, device=dev) * 0.5
        torch.manual_seed(99100 + idx)
        w = torch.randn((H,), dtype=torch.bfloat16, device=dev) * 0.2 + 1.0

        r_q, r_s, r_xr = ref_eager(x.clone(), res.clone(), w.clone(), 1e-6)
        o_q, o_s, o_xr = tp4_layernorm_allgather_quant(x, res, w, 1e-6)
        torch.npu.synchronize()

        q_max = int((o_q.to(torch.int32) - r_q.to(torch.int32)).abs().max().item())
        q_exact = float((o_q == r_q).float().mean().item())
        ds_max = float((o_s - r_s).abs().max().item())
        dq_o = o_q.float() * o_s.unsqueeze(-1)
        dq_r = r_q.float() * r_s.unsqueeze(-1)
        per_row_atol = torch.maximum(torch.full_like(r_s.unsqueeze(-1), 3e-2), 1.05 * r_s.unsqueeze(-1))
        ok_loc = 1 if (
            q_max <= 1
            and q_exact >= 0.99
            and torch.allclose(o_s, r_s, atol=1e-4, rtol=1e-4)
            and torch.allclose(o_xr.float(), r_xr.float(), atol=2e-2, rtol=2e-2)
            and bool(((dq_o - dq_r).abs() <= (per_row_atol + 2e-2 * dq_r.abs())).all().item())
            and float((dq_o - dq_r).abs().mean().item()) < 1e-3
        ) else 0
        ok_t = torch.tensor([ok_loc], dtype=torch.int32, device=dev)
        dist.all_reduce(ok_t, op=dist.ReduceOp.MIN)
        ok_all = (ok_t.item() == 1)

        def bench(fn, warmup=6, iters=25):
            for _ in range(warmup):
                fn()
            torch.npu.synchronize()
            dist.barrier()
            t0 = time.perf_counter()
            for _ in range(iters):
                fn()
            torch.npu.synchronize()
            return (time.perf_counter() - t0) / iters * 1e6

        t_op = bench(lambda: tp4_layernorm_allgather_quant(x, res, w, 1e-6))
        t_eg = bench(lambda: ref_eager(x, res, w, 1e-6))
        t_op_t = torch.tensor([t_op], dtype=torch.float32, device=dev)
        t_eg_t = torch.tensor([t_eg], dtype=torch.float32, device=dev)
        dist.all_reduce(t_op_t, op=dist.ReduceOp.MAX)
        dist.all_reduce(t_eg_t, op=dist.ReduceOp.MAX)
        if rank == 0:
            t_op_m = float(t_op_t.item())
            t_eg_m = float(t_eg_t.item())
            roof = roofline_us(M_loc, H, world)
            sp = t_eg_m / t_op_m
            hap = min(100.0, roof / t_op_m * 100.0)
            sps.append(sp)
            haps.append(hap)
            print(f"[DEV] {name:22s} | ok={ok_all} q_max={q_max} exact={q_exact*100:.2f}% ds={ds_max:.2e} | op={t_op_m:7.1f}us eager={t_eg_m:7.1f}us | {sp:5.2f}x | HAP={hap:5.1f}% (roof={roof:.1f}us)")
    if rank == 0:
        gm_sp = math.exp(sum(math.log(x) for x in sps) / len(sps))
        gm_hap = math.exp(sum(math.log(max(x, 1e-6)) for x in haps) / len(haps))
        print(f"[DEV] Geomean speedup={gm_sp:.3f}x | Geomean HAP={gm_hap:.1f}%")
    dist.destroy_process_group()


if __name__ == "__main__":
    mp.spawn(worker, args=(4,), nprocs=4, join=True)
