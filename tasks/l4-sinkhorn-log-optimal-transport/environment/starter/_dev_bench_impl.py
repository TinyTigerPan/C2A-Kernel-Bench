import argparse, math, time, torch, torch_npu
from solution import forward

HBM_PEAK_BPS = 1.6e12
VEC_FP32_PEAK_FLOPS = 9.2e12

def ref_eager(x, y, log_a, log_b, eps=0.1, n_iters=10):
    B, N, D = x.shape
    M = y.shape[1]
    C = 0.5 * torch.cdist(x, y, p=2.0).pow(2)
    f = torch.zeros((B, N), dtype=torch.float32, device=x.device)
    g = torch.zeros((B, M), dtype=torch.float32, device=x.device)
    for _ in range(n_iters):
        f = -eps * torch.logsumexp((g[:, None, :] - C) / eps + log_b[:, None, :], dim=-1)
        g = -eps * torch.logsumexp((f[:, :, None] - C) / eps + log_a[:, :, None], dim=-2)
    return f.contiguous(), g.contiguous()

def roofline_us(B, N, M, D, n_iters):
    bytes_rw = B * (N * D + M * D + 2 * N + 2 * M) * 4.0
    flops = 2.0 * n_iters * B * N * M * (2.0 * D + 8.0)
    return max(bytes_rw / HBM_PEAK_BPS, flops / VEC_FP32_PEAK_FLOPS) * 1e6

def bench_us(fn, warmup=2, iters=6):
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
        ("ot_pointcloud_n256_m256_d32", 4,  256, 256, 32, 0.1, 10),
        ("ot_bio_n512_m512_d64",        2,  512, 512, 64, 0.1, 10),
        ("ot_vision_n1024_m512_d32",    2, 1024, 512, 32, 0.1, 10),
    ]
    if args.profile:
        torch.manual_seed(4001)
        x = (torch.randn(2, 512, 64, device=dev) * 0.4).contiguous()
        y = (torch.randn(2, 512, 64, device=dev) * 0.4).contiguous()
        la = torch.log_softmax(torch.randn(2, 512, device=dev) * 0.2, dim=-1).contiguous()
        lb = torch.log_softmax(torch.randn(2, 512, device=dev) * 0.2, dim=-1).contiguous()
        for _ in range(3): forward(x, y, la, lb, 0.1, 10)
        torch.npu.synchronize()
        return

    sps, haps = [], []
    for idx, (name, B, N, M, D, eps, n_iters) in enumerate(cases):
        torch.manual_seed(4000 + idx)
        x = (torch.randn(B, N, D, device=dev) * 0.4).contiguous()
        y = (torch.randn(B, M, D, device=dev) * 0.4).contiguous()
        la = torch.log_softmax(torch.randn(B, N, device=dev) * 0.2, dim=-1).contiguous()
        lb = torch.log_softmax(torch.randn(B, M, device=dev) * 0.2, dim=-1).contiguous()
        fr, gr = ref_eager(x, y, la, lb, eps, n_iters)
        fo, go = forward(x, y, la, lb, eps, n_iters)
        torch.npu.synchronize()
        diff = max((fo - fr).abs().max().item(), (go - gr).abs().max().item())
        rel = max(((fo - fr).norm() / fr.norm().clamp_min(1e-8)).item(),
                  ((go - gr).norm() / gr.norm().clamp_min(1e-8)).item())
        ok = torch.allclose(fo, fr, atol=1e-3, rtol=1e-3) and torch.allclose(go, gr, atol=1e-3, rtol=1e-3) and (rel <= 5e-4)
        t_op = bench_us(lambda: forward(x, y, la, lb, eps, n_iters), warmup=1, iters=5)
        t_eg = bench_us(lambda: ref_eager(x, y, la, lb, eps, n_iters), warmup=1, iters=4)
        roof = roofline_us(B, N, M, D, n_iters)
        sp = t_eg / t_op
        hap = min(100.0, roof / t_op * 100.0)
        sps.append(sp); haps.append(hap)
        print(f"[DEV] {name:28s} | ok={ok} max={diff:.2e} relL2={rel:.2e} | op={t_op:8.1f}us eager={t_eg:9.1f}us | {sp:6.2f}x | HAP={hap:5.2f}% (roof={roof:.1f}us)")
    print(f"[DEV] Geomean speedup={math.exp(sum(math.log(x) for x in sps)/len(sps)):.3f}x | Geomean HAP={math.exp(sum(math.log(max(x,1e-6)) for x in haps)/len(haps)):.2f}%")

if __name__ == "__main__":
    main()
