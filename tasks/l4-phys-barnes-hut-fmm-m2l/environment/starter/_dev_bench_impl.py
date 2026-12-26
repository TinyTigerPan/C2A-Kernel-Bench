import argparse, math, time
import torch, torch_npu
from solution import fmm_m2l_translation

HBM_PEAK_BPS = 1.6e12
VEC_FP32_PEAK_FLOPS = 9.2e12

def make_fmm_inputs(N_src, N_tgt, K_list, T_ops, seed, dev, all_empty=False):
    P = 16
    g = torch.Generator(device="cpu").manual_seed(seed)
    M_re = (torch.randn((N_src, P), generator=g) * 0.3).to(dev).contiguous()
    M_im = (torch.randn((N_src, P), generator=g) * 0.3).to(dev).contiguous()
    if all_empty:
        src = torch.full((N_tgt, K_list), -1, dtype=torch.int32, device=dev).contiguous()
    else:
        src = torch.randint(0, max(N_src, 1), (N_tgt, K_list), generator=g, dtype=torch.int32)
        drop = torch.rand((N_tgt, K_list), generator=g) < 0.12
        src = torch.where(drop, torch.tensor(-1, dtype=torch.int32), src).to(dev).contiguous()
    typ = torch.randint(0, T_ops, (N_tgt, K_list), generator=g, dtype=torch.int32).to(dev).contiguous()
    T_re = (torch.randn((T_ops, P, P), generator=g) * 0.15).to(dev).contiguous()
    T_im = (torch.randn((T_ops, P, P), generator=g) * 0.15).to(dev).contiguous()
    return M_re, M_im, src, typ, T_re, T_im

def ref_eager(M_re, M_im, interact_src, interact_type, T_re, T_im):
    N_tgt = interact_src.shape[0]
    P = M_re.shape[1]
    if N_tgt == 0:
        return (
            torch.empty((0, P), dtype=torch.float32, device=M_re.device),
            torch.empty((0, P), dtype=torch.float32, device=M_re.device),
        )
    valid = (interact_src >= 0).float().unsqueeze(-1)
    safe_s = interact_src.clamp(min=0).long()
    t = interact_type.long()
    mr = M_re[safe_s] * valid
    mi = M_im[safe_s] * valid
    tr = T_re[t]
    ti = T_im[t]
    l_re = torch.einsum("nkuv,nkv->nu", tr, mr) - torch.einsum("nkuv,nkv->nu", ti, mi)
    l_im = torch.einsum("nkuv,nkv->nu", tr, mi) + torch.einsum("nkuv,nkv->nu", ti, mr)
    return l_re, l_im

def roofline_us(N_src, N_tgt, K_list, T_ops, P=16):
    bytes_rw = ((N_src * P * 2) + (N_tgt * K_list * 2) + (T_ops * P * P * 2) + (N_tgt * P * 2)) * 4.0
    flops = N_tgt * K_list * (P * P * 8.0)
    return max(bytes_rw / HBM_PEAK_BPS, flops / VEC_FP32_PEAK_FLOPS) * 1e6

def bench_us(fn, warmup=5, iters=15):
    for _ in range(warmup): fn()
    torch.npu.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters): fn()
    torch.npu.synchronize()
    return (time.perf_counter() - t0) / iters * 1e6

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", action="store_true")
    args = ap.parse_args()
    dev = torch.device("npu:0")
    cases = [
        ("fmm_m2l_n1k_k32", 1024, 1024, 32, 189),
        ("fmm_m2l_n2k_k32", 2048, 2048, 32, 189),
        ("fmm_m2l_n4k_k64", 4096, 4096, 64, 189),
    ]
    if args.profile:
        inps = make_fmm_inputs(2048, 2048, 32, 189, 42, dev)
        for _ in range(4): fmm_m2l_translation(*inps)
        torch.npu.synchronize()
        return
    sps, haps = [], []
    for idx, (name, Ns, Nt, Kl, To) in enumerate(cases):
        inps = make_fmm_inputs(Ns, Nt, Kl, To, 42 + idx, dev)
        lr_r, li_r = ref_eager(*inps)
        lr_o, li_o = fmm_m2l_translation(*inps)
        torch.npu.synchronize()
        d_re = (lr_o - lr_r).abs().max().item()
        d_im = (li_o - li_r).abs().max().item()
        ok = torch.allclose(lr_o, lr_r, atol=1e-4, rtol=1e-4) and torch.allclose(li_o, li_r, atol=1e-4, rtol=1e-4)
        t_op = bench_us(lambda: fmm_m2l_translation(*inps))
        t_eg = bench_us(lambda: ref_eager(*inps), warmup=3, iters=10)
        roof = roofline_us(Ns, Nt, Kl, To)
        sp = t_eg / t_op
        hap = min(100.0, roof / t_op * 100.0)
        sps.append(sp); haps.append(hap)
        print(f"[DEV] {name:24s} | ok={ok} d_re={d_re:.2e} d_im={d_im:.2e} | op={t_op:9.2f}us eager={t_eg:9.2f}us | {sp:6.2f}x | HAP={hap:5.1f}% (roof={roof:.1f}us)")
    print(f"[DEV] Geomean speedup={math.exp(sum(math.log(x) for x in sps)/len(sps)):.3f}x | Geomean HAP={math.exp(sum(math.log(max(x,1e-6)) for x in haps)/len(haps)):.1f}%")

if __name__ == "__main__":
    main()
