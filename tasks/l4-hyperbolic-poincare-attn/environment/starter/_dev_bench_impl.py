import argparse, math, time, torch, torch_npu
from solution import forward

HBM_PEAK_BPS = 1.6e12
VEC_FP32_PEAK_FLOPS = 9.2e12

def make_poincare_ball(shape, c, seed, dev):
    torch.manual_seed(seed)
    x = torch.randn(shape, device=dev, dtype=torch.float32)
    nrm = x.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    rad = (torch.rand(shape[:-1] + (1,), device=dev) * 0.75 + 0.05) / math.sqrt(c)
    return (x / nrm * rad).contiguous()

def ref_eager(q, k, v, beta=1.0, c=1.0):
    nq = (q * q).sum(dim=-1, keepdim=True)
    nk = (k * k).sum(dim=-1, keepdim=True)
    sqdist = (nq + nk.transpose(-1, -2) - 2.0 * (q @ k.transpose(-1, -2))).clamp_min(0.0)
    denom = ((1.0 - c * nq) * (1.0 - c * nk.transpose(-1, -2))).clamp_min(1e-6)
    arg = (1.0 + 2.0 * c * sqdist / denom).clamp_min(1.0 + 1e-6)
    d_h = (1.0 / math.sqrt(c)) * torch.log(arg + torch.sqrt(arg * arg - 1.0))
    alpha = (-beta * d_h).softmax(dim=-1)
    nv = (v * v).sum(dim=-1, keepdim=True)
    v_k = (2.0 * v) / (1.0 + c * nv)
    nvk = (v_k * v_k).sum(dim=-1, keepdim=True)
    gamma = torch.rsqrt((1.0 - c * nvk).clamp_min(1e-6))
    w = alpha * gamma.transpose(-1, -2)
    m_k = (w @ v_k) / w.sum(dim=-1, keepdim=True)
    nmk = (m_k * m_k).sum(dim=-1, keepdim=True)
    out = m_k / (1.0 + torch.sqrt((1.0 - c * nmk).clamp_min(1e-6)))
    return out.contiguous()

def roofline_us(B, H, N, D):
    bytes_rw = 4.0 * B * H * N * D * 4.0
    flops = B * H * N * N * (4.0 * D + 24.0)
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
        ("hyp_graph_n256_d32", 2, 8,  256, 32, 1.5, 1.0),
        ("hyp_tree_n512_d64",  2, 8,  512, 64, 1.0, 1.0),
        ("hyp_llm_n1024_d64",  2, 8, 1024, 64, 2.0, 0.5),
    ]
    if args.profile:
        q = make_poincare_ball((2, 8, 512, 64), 1.0, 3903, dev)
        k = make_poincare_ball((2, 8, 512, 64), 1.0, 3904, dev)
        v = make_poincare_ball((2, 8, 512, 64), 1.0, 3905, dev)
        for _ in range(3): forward(q, k, v, 1.0, 1.0)
        torch.npu.synchronize()
        return

    sps, haps = [], []
    for idx, (name, B, H, N, D, beta, c) in enumerate(cases):
        q = make_poincare_ball((B, H, N, D), c, 3900 + idx*3, dev)
        k = make_poincare_ball((B, H, N, D), c, 3901 + idx*3, dev)
        v = make_poincare_ball((B, H, N, D), c, 3902 + idx*3, dev)
        y_ref = ref_eager(q, k, v, beta, c)
        y_op = forward(q, k, v, beta, c)
        torch.npu.synchronize()
        diff = (y_op - y_ref).abs().max().item()
        rel_l2 = ((y_op - y_ref).norm() / y_ref.norm().clamp_min(1e-8)).item()
        ok = torch.allclose(y_op, y_ref, atol=1e-4, rtol=1e-3) and (rel_l2 <= 5e-4)
        t_op = bench_us(lambda: forward(q, k, v, beta, c), warmup=1, iters=5)
        t_eg = bench_us(lambda: ref_eager(q, k, v, beta, c), warmup=1, iters=4)
        roof = roofline_us(B, H, N, D)
        sp = t_eg / t_op
        hap = min(100.0, roof / t_op * 100.0)
        sps.append(sp); haps.append(hap)
        print(f"[DEV] {name:20s} | ok={ok} max={diff:.2e} relL2={rel_l2:.2e} | op={t_op:8.1f}us eager={t_eg:9.1f}us | {sp:6.2f}x | HAP={hap:5.2f}% (roof={roof:.1f}us)")
    print(f"[DEV] Geomean speedup={math.exp(sum(math.log(x) for x in sps)/len(sps)):.3f}x | Geomean HAP={math.exp(sum(math.log(max(x,1e-6)) for x in haps)/len(haps)):.2f}%")

if __name__ == "__main__":
    main()
