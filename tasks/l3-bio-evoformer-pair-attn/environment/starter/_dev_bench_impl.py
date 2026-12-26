import argparse, math, time, torch, torch_npu
from solution import evoformer_pair_attn

HBM_PEAK_BPS = 1.6e12
CUBE_PEAK_FLOPS = 313.0e12

def ref_eager(q, k, v, pair_bias, mask, gate, scale=None):
    if scale is None:
        scale = 1.0 / math.sqrt(q.size(-1))
    scores = torch.matmul(q.float(), k.float().transpose(-1, -2)) * scale
    scores = scores + pair_bias.float() + mask.float()
    probs = torch.softmax(scores, dim=-1)
    attn = torch.matmul(probs, v.float())
    out = attn * torch.sigmoid(gate.float())
    return out.to(torch.bfloat16)

def roofline_us(B, H, N, D):
    bytes_rw = (5 * B * H * N * D + B * H * N * N) * 2.0 + B * N * 4.0
    flops = 4.0 * B * H * N * N * D
    return max(bytes_rw / HBM_PEAK_BPS, flops / CUBE_PEAK_FLOPS) * 1e6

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
        ("evo_b8_h4_n128_d32",   8, 4, 128, 32),
        ("evo_b16_h4_n256_d32", 16, 4, 256, 32),
        ("evo_b8_h8_n256_d64",   8, 8, 256, 64),
    ]
    if args.profile:
        B, H, N, D = 8, 4, 256, 32
        q = torch.randn(B, H, N, D, dtype=torch.bfloat16, device=dev) * 0.5
        k = torch.randn(B, H, N, D, dtype=torch.bfloat16, device=dev) * 0.5
        v = torch.randn(B, H, N, D, dtype=torch.bfloat16, device=dev) * 0.5
        pb = torch.randn(B, H, N, N, dtype=torch.bfloat16, device=dev) * 0.3
        mk = torch.zeros(B, 1, 1, N, dtype=torch.float32, device=dev)
        gt = torch.randn(B, H, N, D, dtype=torch.bfloat16, device=dev)
        for _ in range(5):
            evoformer_pair_attn(q, k, v, pb, mk, gt)
        torch.npu.synchronize()
        return

    sps, haps = [], []
    for idx, (name, B, H, N, D) in enumerate(cases):
        torch.manual_seed(42 + idx)
        q = torch.randn(B, H, N, D, dtype=torch.bfloat16, device=dev) * 0.5
        k = torch.randn(B, H, N, D, dtype=torch.bfloat16, device=dev) * 0.5
        v = torch.randn(B, H, N, D, dtype=torch.bfloat16, device=dev) * 0.5
        pb = torch.randn(B, H, N, N, dtype=torch.bfloat16, device=dev) * 0.3
        mk = torch.zeros(B, 1, 1, N, dtype=torch.float32, device=dev)
        mk[:, :, :, -min(8, N//4):] = -1e4
        gt = torch.randn(B, H, N, D, dtype=torch.bfloat16, device=dev)
        y_ref = ref_eager(q, k, v, pb, mk, gt)
        y_op = evoformer_pair_attn(q, k, v, pb, mk, gt)
        torch.npu.synchronize()
        diff = (y_op.float() - y_ref.float()).abs().max().item()
        ok = torch.allclose(y_op.float(), y_ref.float(), atol=2.5e-2, rtol=2.5e-2)
        t_op = bench_us(lambda: evoformer_pair_attn(q, k, v, pb, mk, gt))
        t_eg = bench_us(lambda: ref_eager(q, k, v, pb, mk, gt), warmup=4, iters=10)
        roof = roofline_us(B, H, N, D)
        sp = t_eg / t_op
        hap = min(100.0, roof / t_op * 100.0)
        sps.append(sp); haps.append(hap)
        print(f"[DEV] {name:24s} | ok={ok} diff={diff:.2e} | op={t_op:9.2f}us eager={t_eg:9.2f}us | {sp:6.2f}x | HAP={hap:5.1f}% (roof={roof:.1f}us)")
    print(f"[DEV] Geomean speedup={math.exp(sum(math.log(x) for x in sps)/len(sps)):.3f}x | Geomean HAP={math.exp(sum(math.log(max(x,1e-6)) for x in haps)/len(haps)):.1f}%")

if __name__ == "__main__":
    main()
