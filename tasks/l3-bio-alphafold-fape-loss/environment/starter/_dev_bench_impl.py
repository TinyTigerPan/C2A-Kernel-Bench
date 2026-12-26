import argparse, math, time
import torch, torch_npu
from solution import alphafold_fape_loss

HBM_PEAK_BPS = 1.6e12
VEC_FP32_PEAK_FLOPS = 9.2e12

def make_fape(B, N, seed, dev):
    g = torch.Generator(device="cpu").manual_seed(seed)
    Rp, _ = torch.linalg.qr(torch.randn((B, N, 3, 3), generator=g))
    Rt, _ = torch.linalg.qr(torch.randn((B, N, 3, 3), generator=g))
    tp = torch.randn((B, N, 3), generator=g) * 15.0
    tt = tp + torch.randn((B, N, 3), generator=g) * 2.5
    xp = torch.randn((B, N, 3), generator=g) * 15.0
    xt = xp + torch.randn((B, N, 3), generator=g) * 2.5
    return tuple(t.to(dev).contiguous() for t in (Rp, tp, xp, Rt, tt, xt))

def ref_eager(Rp, tp, xp, Rt, tt, xt, clamp_dist=10.0, eps=1e-4):
    dp = xp.unsqueeze(1) - tp.unsqueeze(2)
    lp = torch.einsum("binm,bijn->bijm", Rp, dp)
    dt = xt.unsqueeze(1) - tt.unsqueeze(2)
    lt = torch.einsum("binm,bijn->bijm", Rt, dt)
    diff = lp - lt
    dist = torch.sqrt((diff * diff).sum(dim=-1) + eps)
    return dist.clamp(max=clamp_dist).mean(dim=-1) / clamp_dist

def roofline_us(B, N):
    bytes_rw = B * N * 31.0 * 4.0
    flops = B * N * N * 52.0
    return max(bytes_rw / HBM_PEAK_BPS, flops / VEC_FP32_PEAK_FLOPS) * 1e6

def bench_us(fn, warmup=4, iters=15):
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
        ("af3_monomer_b2_n256",  2,  256),
        ("af3_domain_b2_n512",   2,  512),
        ("af3_complex_b1_n1024", 1, 1024),
    ]
    if args.profile:
        inp = make_fape(2, 512, 42, dev)
        for _ in range(5): alphafold_fape_loss(*inp)
        torch.npu.synchronize()
        return
    sps, haps = [], []
    for idx, (name, B, N) in enumerate(cases):
        inp = make_fape(B, N, 42 + idx, dev)
        ref = ref_eager(*inp)
        op = alphafold_fape_loss(*inp)
        torch.npu.synchronize()
        err = (op - ref).abs().max().item()
        ok = torch.allclose(op, ref, atol=1e-4, rtol=1e-4)
        t_op = bench_us(lambda: alphafold_fape_loss(*inp))
        t_eg = bench_us(lambda: ref_eager(*inp), warmup=3, iters=10)
        roof = roofline_us(B, N)
        sp = t_eg / t_op
        hap = min(100.0, roof / t_op * 100.0)
        sps.append(sp); haps.append(hap)
        print(f"[DEV] {name:24s} | ok={ok} err={err:.2e} | op={t_op:8.2f}us eager={t_eg:9.2f}us | {sp:6.2f}x | HAP={hap:5.1f}% (roof={roof:.1f}us)")
    print(f"[DEV] Geomean speedup={math.exp(sum(math.log(x) for x in sps)/len(sps)):.3f}x | Geomean HAP={math.exp(sum(math.log(max(x,1e-6)) for x in haps)/len(haps)):.1f}%")

if __name__ == "__main__":
    main()
