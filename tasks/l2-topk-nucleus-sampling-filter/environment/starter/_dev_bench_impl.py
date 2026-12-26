import argparse
import math
import time
import torch
import torch_npu  # noqa: F401
from solution import topk_nucleus_sampling_filter

HBM_PEAK_BPS = 1.6e12


def make_logits(B, V, seed, dev):
    torch.manual_seed(seed)
    x = torch.randn((B, V), dtype=torch.float32, device=dev) * 2.5
    if V > 0:
        x = x + (1e-5 * torch.arange(V, device=dev, dtype=torch.float32) / V)
    return x.contiguous()


def ref_correctness(logits, top_k=32, top_p=0.9, temperature=1.0):
    scaled = logits.float() / float(temperature)
    order = torch.argsort(scaled, dim=-1, descending=True, stable=True)
    topk_i = order[:, :top_k]
    probs = torch.softmax(scaled, dim=-1)
    topk_p = torch.gather(probs, dim=-1, index=topk_i)
    cum = torch.cumsum(topk_p, dim=-1)
    excl_cum = torch.zeros_like(topk_p)
    if top_k > 1:
        excl_cum[:, 1:] = cum[:, :-1]
    keep = excl_cum < top_p
    keep[:, 0] = True
    kept_p = torch.where(keep, topk_p, torch.zeros_like(topk_p))
    out_p = kept_p / kept_p.sum(dim=-1, keepdim=True)
    return topk_i.to(torch.int32), out_p


def ref_eager(logits, top_k=32, top_p=0.9, temperature=1.0):
    probs = torch.softmax(logits.float() / float(temperature), dim=-1)
    topk_p, topk_i = torch.topk(probs, k=top_k, dim=-1, largest=True, sorted=True)
    cum = torch.cumsum(topk_p, dim=-1)
    excl_cum = torch.zeros_like(topk_p)
    if top_k > 1:
        excl_cum[:, 1:] = cum[:, :-1]
    keep = excl_cum < top_p
    keep[:, 0] = True
    kept_p = torch.where(keep, topk_p, torch.zeros_like(topk_p))
    out_p = kept_p / kept_p.sum(dim=-1, keepdim=True)
    return topk_i.to(torch.int32), out_p


def roofline_us(B, V, K):
    bytes_rw = float(B) * (float(V) * 4.0 + float(K) * 8.0)
    return (bytes_rw / HBM_PEAK_BPS) * 1e6


def bench_us(fn, warmup=10, iters=30):
    for _ in range(warmup):
        fn()
    torch.npu.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.npu.synchronize()
    return (time.perf_counter() - t0) / iters * 1e6


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", action="store_true")
    args = ap.parse_args()
    dev = torch.device("npu:0")

    if args.profile:
        logits = make_logits(64, 65536, 42, dev)
        for _ in range(5):
            topk_nucleus_sampling_filter(logits, 32, 0.95, 1.0)
        torch.npu.synchronize()
        return

    cases = [
        ("decode_b8_v32k_k32",   8,  32000, 32, 0.9,  1.0),
        ("decode_b64_v65k_k32", 64,  65536, 32, 0.95, 1.0),
        ("qwen_b64_v152k_k32",  64, 152064, 32, 0.9,  1.0),
    ]
    sps, haps = [], []
    all_ok = True
    for idx, (name, B, V, K, tp, temp) in enumerate(cases):
        logits = make_logits(B, V, 100 + idx, dev)
        ri, rp = ref_correctness(logits, K, tp, temp)
        oi, op = topk_nucleus_sampling_filter(logits, K, tp, temp)
        torch.npu.synchronize()
        idx_ok = bool((oi == ri).all().item())
        diff = (op - rp).abs().max().item()
        ok = idx_ok and torch.isfinite(op).all().item() and torch.allclose(op, rp, atol=1e-4, rtol=1e-4)
        all_ok = all_ok and ok
        t_op = bench_us(lambda: topk_nucleus_sampling_filter(logits, K, tp, temp), warmup=8, iters=25)
        t_eg = bench_us(lambda: ref_eager(logits, K, tp, temp), warmup=5, iters=15)
        roof = roofline_us(B, V, K)
        sp = t_eg / t_op
        hap = min(100.0, roof / t_op * 100.0)
        sps.append(sp)
        haps.append(hap)
        print(f"[DEV] {name:22s} | ok={ok} idx={idx_ok} diff={diff:.2e} | op={t_op:8.2f}us eager={t_eg:8.2f}us | {sp:6.2f}x | HAP={hap:5.1f}% (roof={roof:.1f}us)")
    gm_sp = math.exp(sum(math.log(x) for x in sps) / len(sps))
    gm_hap = math.exp(sum(math.log(max(x, 1e-6)) for x in haps) / len(haps))
    print(f"[DEV] Geomean speedup={gm_sp:.3f}x | Geomean HAP={gm_hap:.1f}%")
    if not all_ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
