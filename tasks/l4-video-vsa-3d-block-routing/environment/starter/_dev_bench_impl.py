import argparse, math, time, torch, torch_npu
from solution import forward

HBM_PEAK_BPS = 1.6e12
CUBE_PEAK_FLOPS = 313.0e12

def ref_eager(q, k, v, topk_cuboids=8):
    B, H, T, Y, X, D = q.shape
    NT, NY, NX = T // 2, Y // 4, X // 4
    M = NT * NY * NX
    K_eff = min(topk_cuboids, M)
    def to_cub(x):
        return x.reshape(B * H, NT, 2, NY, 4, NX, 4, D).permute(0, 1, 3, 5, 2, 4, 6, 7).reshape(B * H, M, 32, D)
    qc, kc, vc = to_cub(q).float(), to_cub(k).float(), to_cub(v).float()
    qp, kp = qc.mean(dim=2), kc.mean(dim=2)
    scores = qp @ kp.transpose(-1, -2)
    topk = scores.argsort(dim=-1, descending=True, stable=True)[..., :K_eff]
    bh_idx = torch.arange(B * H, device=q.device)[:, None, None]
    k_sel = kc[bh_idx, topk].reshape(B * H, M, K_eff * 32, D)
    v_sel = vc[bh_idx, topk].reshape(B * H, M, K_eff * 32, D)
    logits = (qc @ k_sel.transpose(-1, -2)) / math.sqrt(D)
    probs = logits.softmax(dim=-1)
    out_c = (probs @ v_sel).reshape(B * H, NT, NY, NX, 2, 4, 4, D).permute(0, 1, 4, 2, 5, 3, 6, 7).reshape(B, H, T, Y, X, D)
    return out_c.to(torch.bfloat16).contiguous()

def roofline_us(B, H, T, Y, X, D, topk):
    M = (T // 2) * (Y // 4) * (X // 4)
    N = T * Y * X
    K_eff = min(topk, M)
    flops = 2.0 * B * H * M * M * D + 4.0 * B * H * N * (32 * K_eff) * D
    bytes_rw = 4.0 * B * H * N * D * 2.0
    return max(bytes_rw / HBM_PEAK_BPS, flops / CUBE_PEAK_FLOPS) * 1e6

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
        ("vsa_wan_4x16x16_k8",   1, 12, 4, 16, 16, 128,  8),
        ("vsa_wan_8x16x24_k8",   1, 12, 8, 16, 24, 128,  8),
        ("vsa_wan_8x24x32_k16",  1, 12, 8, 24, 32, 128, 16),
    ]
    if args.profile:
        torch.manual_seed(3701)
        q = (torch.randn(1, 12, 8, 16, 24, 128, device=dev) * 0.5).to(torch.bfloat16).contiguous()
        k = (torch.randn(1, 12, 8, 16, 24, 128, device=dev) * 0.5).to(torch.bfloat16).contiguous()
        v = (torch.randn(1, 12, 8, 16, 24, 128, device=dev) * 0.5).to(torch.bfloat16).contiguous()
        for _ in range(3): forward(q, k, v, 8)
        torch.npu.synchronize()
        return

    sps, haps = [], []
    for idx, (name, B, H, T, Y, X, D, topk) in enumerate(cases):
        torch.manual_seed(3700 + idx)
        q = (torch.randn(B, H, T, Y, X, D, device=dev) * 0.5).to(torch.bfloat16).contiguous()
        k = (torch.randn(B, H, T, Y, X, D, device=dev) * 0.5).to(torch.bfloat16).contiguous()
        v = (torch.randn(B, H, T, Y, X, D, device=dev) * 0.5).to(torch.bfloat16).contiguous()
        y_ref = ref_eager(q, k, v, topk)
        y_op = forward(q, k, v, topk)
        torch.npu.synchronize()
        diff = (y_op.float() - y_ref.float()).abs().max().item()
        rel_l2 = ((y_op.float() - y_ref.float()).norm() / y_ref.float().norm().clamp_min(1e-8)).item()
        ok = torch.allclose(y_op.float(), y_ref.float(), atol=0.012, rtol=0.025) and (rel_l2 <= 0.008)
        t_op = bench_us(lambda: forward(q, k, v, topk), warmup=1, iters=5)
        t_eg = bench_us(lambda: ref_eager(q, k, v, topk), warmup=1, iters=4)
        roof = roofline_us(B, H, T, Y, X, D, topk)
        sp = t_eg / t_op
        hap = min(100.0, roof / t_op * 100.0)
        sps.append(sp); haps.append(hap)
        print(f"[DEV] {name:24s} | ok={ok} max={diff:.2e} relL2={rel_l2:.2e} | op={t_op:8.1f}us eager={t_eg:9.1f}us | {sp:6.2f}x | HAP={hap:5.2f}% (roof={roof:.1f}us)")
    print(f"[DEV] Geomean speedup={math.exp(sum(math.log(x) for x in sps)/len(sps)):.3f}x | Geomean HAP={math.exp(sum(math.log(max(x,1e-6)) for x in haps)/len(haps)):.2f}%")

if __name__ == "__main__":
    main()
