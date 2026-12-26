import argparse, math, time, torch, torch_npu
from solution import moe_grouped_topk_noaux

HBM_PEAK_BPS = 1.6e12

def ref_eager(logits, bias, scaling=2.5):
    M, E = logits.shape
    scores = torch.sigmoid(logits.float())
    biased = scores + bias.float().unsqueeze(0)
    g_biased = biased.view(M, 8, 32)
    g_top2 = torch.topk(g_biased, k=2, dim=-1, largest=True, sorted=False).values.sum(dim=-1)
    _, g_order = torch.sort(g_top2, dim=-1, descending=True, stable=True)
    top_g = g_order[:, :4]
    g_mask = torch.zeros(M, 8, dtype=torch.bool, device=logits.device)
    g_mask.scatter_(1, top_g, True)
    masked = biased.masked_fill(~g_mask.unsqueeze(-1).expand(M, 8, 32).reshape(M, 256), float("-inf"))
    _, top_ids = torch.sort(masked, dim=-1, descending=True, stable=True)
    top_ids = top_ids[:, :8].to(torch.int32)
    sel_scores = scores.gather(1, top_ids.long())
    weights = (sel_scores / (sel_scores.sum(dim=-1, keepdim=True) + 1e-20)) * scaling
    return weights, top_ids

def roofline_us(M):
    bytes_rw = (M * 256 + 256 + M * 8 * 2) * 4.0
    return (bytes_rw / HBM_PEAK_BPS) * 1e6

def bench_us(fn, warmup=5, iters=20):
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
        ("decode_m64_e256", 64),
        ("decode_m512_e256", 512),
        ("prefill_m4096_e256", 4096),
    ]
    if args.profile:
        logits = torch.randn(4096, 256, dtype=torch.float32, device=dev) * 1.5
        bias = torch.randn(256, dtype=torch.float32, device=dev) * 0.2
        for _ in range(5): moe_grouped_topk_noaux(logits, bias, 2.5)
        torch.npu.synchronize()
        return

    sps, haps = [], []
    for idx, (name, M) in enumerate(cases):
        torch.manual_seed(101 + idx)
        logits = torch.randn(M, 256, dtype=torch.float32, device=dev) * 1.5
        bias = torch.randn(256, dtype=torch.float32, device=dev) * 0.2
        w_ref, i_ref = ref_eager(logits, bias, 2.5)
        w_op, i_op = moe_grouped_topk_noaux(logits, bias, 2.5)
        torch.npu.synchronize()
        id_ok = bool(torch.equal(i_op, i_ref))
        rel_l2 = ((w_op - w_ref).norm() / w_ref.norm().clamp_min(1e-8)).item()
        ok = id_ok and rel_l2 < 1e-4
        t_op = bench_us(lambda: moe_grouped_topk_noaux(logits, bias, 2.5))
        t_eg = bench_us(lambda: ref_eager(logits, bias, 2.5))
        roof = roofline_us(M)
        sp = t_eg / t_op
        hap = min(100.0, roof / t_op * 100.0)
        sps.append(sp); haps.append(hap)
        print(f"[DEV] {name:24s} | ok={ok} (ids={id_ok} rel_l2={rel_l2:.2e}) | op={t_op:7.1f}us eager={t_eg:7.1f}us | {sp:6.2f}x | HAP={hap:5.2f}%")
    print(f"[DEV] Geomean speedup={math.exp(sum(math.log(x) for x in sps)/len(sps)):.3f}x | Geomean HAP={math.exp(sum(math.log(max(x,1e-6)) for x in haps)/len(haps)):.2f}%")

if __name__ == "__main__":
    main()
