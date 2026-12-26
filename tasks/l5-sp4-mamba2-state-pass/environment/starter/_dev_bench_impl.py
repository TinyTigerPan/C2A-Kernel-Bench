import math, os, time
import torch, torch_npu
import torch.distributed as dist
import torch.multiprocessing as mp
from solution import sp4_mamba2_state_pass

HBM_PEAK_BPS = 1.6e12
HCCS_PEAK_BPS = 196.0e9

def ref_eager(y_local, C_local, dA_cumsum_local, chunk_state_local, chunk_decay_local, group=None):
    world = dist.get_world_size(group)
    rank = dist.get_rank(group)
    B, H, P, N_st = chunk_state_local.shape
    all_states = torch.empty((world, B, H, P, N_st), dtype=chunk_state_local.dtype, device=chunk_state_local.device)
    all_decays = torch.empty((world, B, H), dtype=chunk_decay_local.dtype, device=chunk_decay_local.device)
    dist.all_gather_into_tensor(all_states, chunk_state_local.contiguous(), group=group)
    dist.all_gather_into_tensor(all_decays, chunk_decay_local.contiguous(), group=group)

    h_init = torch.zeros((B, H, P, N_st), dtype=torch.float32, device=y_local.device)
    for r in range(rank):
        h_init = all_decays[r].unsqueeze(-1).unsqueeze(-1) * h_init + all_states[r]
    final_state = all_decays[rank].unsqueeze(-1).unsqueeze(-1) * h_init + all_states[rank]
    if y_local.size(1) == 0:
        return y_local.clone(), final_state
    corr = torch.einsum("bhpn,bthn->bthp", h_init, C_local)
    y_global = y_local + torch.exp(dA_cumsum_local).unsqueeze(-1) * corr
    return y_global, final_state

def roofline_us(B, S, H, P, N_st, world=4):
    comm_bytes = ((world - 1.0) / world) * (world * (B * H * P * N_st + B * H) * 4.0)
    hbm_bytes = (2.0 * B * S * H * P + B * S * H * N_st + B * S * H + (world + 1.0) * B * H * P * N_st) * 4.0
    return max(comm_bytes / HCCS_PEAK_BPS, hbm_bytes / HBM_PEAK_BPS) * 1e6

def worker(rank, world):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = "29741"
    torch.npu.set_device(rank)
    dist.init_process_group("hccl", rank=rank, world_size=world)
    dev = torch.device(f"npu:{rank}")

    cases = [
        ("sp4_b2_s128_h16_p64_n64", 2, 128, 16, 64, 64),
        ("sp4_b4_s256_h16_p64_n64", 4, 256, 16, 64, 64),
        ("sp4_b4_s512_h16_p64_n64", 4, 512, 16, 64, 64),
    ]
    sps, haps = [], []
    for idx, (name, B, S, H, P, N_st) in enumerate(cases):
        torch.manual_seed(10900 + idx * 10 + rank)
        y_loc = torch.randn(B, S, H, P, dtype=torch.float32, device=dev) * 0.5
        C_loc = torch.randn(B, S, H, N_st, dtype=torch.float32, device=dev) * (1.0 / math.sqrt(N_st))
        dA_cs = -torch.rand(B, S, H, dtype=torch.float32, device=dev).cumsum(dim=1) * 0.01
        c_st = torch.randn(B, H, P, N_st, dtype=torch.float32, device=dev) * 0.25
        c_dec = torch.exp(-torch.rand(B, H, dtype=torch.float32, device=dev) * 0.5)

        y_ref, f_ref = ref_eager(y_loc, C_loc, dA_cs, c_st, c_dec)
        y_op, f_op = sp4_mamba2_state_pass(y_loc, C_loc, dA_cs, c_st, c_dec)
        torch.npu.synchronize()
        d1 = (y_op - y_ref).abs().max().item()
        d2 = (f_op - f_ref).abs().max().item()
        ok_loc = 1 if (torch.allclose(y_op, y_ref, atol=1e-4, rtol=1e-4) and torch.allclose(f_op, f_ref, atol=1e-4, rtol=1e-4)) else 0
        ok_t = torch.tensor([ok_loc], dtype=torch.int32, device=dev)
        dist.all_reduce(ok_t, op=dist.ReduceOp.MIN)
        ok_all = (ok_t.item() == 1)

        def bench(fn, warmup=6, iters=20):
            for _ in range(warmup): fn()
            torch.npu.synchronize()
            dist.barrier()
            t0 = time.perf_counter()
            for _ in range(iters): fn()
            torch.npu.synchronize()
            return (time.perf_counter() - t0) / iters * 1e6

        t_op = bench(lambda: sp4_mamba2_state_pass(y_loc, C_loc, dA_cs, c_st, c_dec))
        t_eg = bench(lambda: ref_eager(y_loc, C_loc, dA_cs, c_st, c_dec))
        if rank == 0:
            roof = roofline_us(B, S, H, P, N_st, world)
            sp = t_eg / t_op
            hap = min(100.0, roof / t_op * 100.0)
            sps.append(sp); haps.append(hap)
            print(f"[DEV] {name:26s} | ok={ok_all} diff=({d1:.2e},{d2:.2e}) | op={t_op:7.1f}us eager={t_eg:7.1f}us | {sp:5.2f}x | HAP={hap:5.1f}% (roof={roof:.1f}us)")
    if rank == 0:
        print(f"[DEV] Geomean speedup={math.exp(sum(math.log(x) for x in sps)/len(sps)):.3f}x | Geomean HAP={math.exp(sum(math.log(max(x,1e-6)) for x in haps)/len(haps)):.1f}%")
    dist.destroy_process_group()

if __name__ == "__main__":
    mp.spawn(worker, args=(4,), nprocs=4, join=True)
