import math, time
import torch, torch_npu
from solution import mla_merge_attn_states

HBM_PEAK_BPS = 1.6e12

def ref_eager(split_out, split_lse):
    B, K, H, D = split_out.shape
    if B == 0:
        return torch.empty(0, H, D, dtype=split_out.dtype, device=split_out.device), torch.empty(0, H, dtype=torch.float32, device=split_lse.device)
    clean_lse = torch.where(torch.isinf(split_lse), torch.full_like(split_lse, float("-inf")), split_lse)
    max_lse = clean_lse.amax(dim=1)
    all_inf = torch.isinf(max_lse) & (max_lse < 0)
    safe_max = torch.where(all_inf, torch.zeros_like(max_lse), max_lse)
    w = torch.exp(clean_lse - safe_max.unsqueeze(1))
    w = torch.where(torch.isinf(clean_lse), torch.zeros_like(w), w)
    sum_w = w.sum(dim=1)
    safe_sum = torch.where(all_inf, torch.ones_like(sum_w), sum_w)
    merged_lse = torch.where(all_inf, torch.full_like(max_lse, float("-inf")), safe_max + torch.log(safe_sum))
    norm_w = w / safe_sum.unsqueeze(1)
    out = (split_out.float() * norm_w.unsqueeze(-1)).sum(dim=1)
    out = torch.where(all_inf.unsqueeze(-1), torch.zeros_like(out), out)
    return out.to(torch.bfloat16), merged_lse

def roofline_us(B, K, H, D):
    total_bytes = B * K * H * D * 2.0 + B * K * H * 4.0 + B * H * D * 2.0 + B * H * 4.0
    return (total_bytes / HBM_PEAK_BPS) * 1e6

def bench_us(fn, warmup=10, iters=30):
    for _ in range(warmup): fn()
    torch.npu.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters): fn()
    torch.npu.synchronize()
    return (time.perf_counter() - t0) / iters * 1e6

def main():
    dev = torch.device("npu:0")
    cases = [
        ("decode_b16_k8_h128_d128", 16,  8, 128, 128),
        ("decode_b64_k8_h128_d128", 64,  8, 128, 128),
        ("mla_b64_k16_h128_d512",   64, 16, 128, 512),
    ]
    sps, haps = [], []
    for idx, (name, B, K, H, D) in enumerate(cases):
        torch.manual_seed(300 + idx)
        so = torch.randn(B, K, H, D, dtype=torch.bfloat16, device=dev)
        sl = torch.randn(B, K, H, dtype=torch.float32, device=dev) * 2.0 + 4.0
        o_ref, l_ref = ref_eager(so, sl)
        o_op, l_op = mla_merge_attn_states(so, sl)
        torch.npu.synchronize()
        do = (o_op.float() - o_ref.float()).abs().max().item()
        dl = (l_op - l_ref).abs().max().item()
        ok = torch.allclose(o_op.float(), o_ref.float(), atol=2e-2, rtol=2e-2) and torch.allclose(l_op, l_ref, atol=1e-4, rtol=1e-4)
        t_op = bench_us(lambda: mla_merge_attn_states(so, sl))
        t_eg = bench_us(lambda: ref_eager(so, sl), warmup=5, iters=15)
        roof = roofline_us(B, K, H, D)
        sp = t_eg / t_op
        hap = min(100.0, roof / t_op * 100.0)
        sps.append(sp); haps.append(hap)
        print(f"[DEV] {name:26s} | ok={ok} do={do:.2e} dl={dl:.2e} | op={t_op:8.2f}us eager={t_eg:8.2f}us | {sp:6.2f}x | HAP={hap:5.1f}% (roof={roof:.1f}us)")
    gm = lambda xs: math.exp(sum(math.log(max(v, 1e-9)) for v in xs) / len(xs))
    print(f"[DEV] Geomean speedup={gm(sps):.3f}x | Geomean HAP={gm(haps):.1f}%")

if __name__ == "__main__":
    main()
