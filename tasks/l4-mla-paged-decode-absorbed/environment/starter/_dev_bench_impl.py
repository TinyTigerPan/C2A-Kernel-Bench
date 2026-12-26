import argparse, math, time, torch, torch_npu
from solution import mla_paged_decode_absorbed

HBM_PEAK_BPS = 1.6e12
CUBE_PEAK_FLOPS = 313.0e12

def ref_eager(q_nope, q_pe, ckv_cache, kpe_cache, page_table, seq_lens, sm_scale):
    B, H, Dc = q_nope.shape
    ps = ckv_cache.shape[1]
    out = torch.zeros(B, H, Dc, dtype=torch.bfloat16, device=q_nope.device)
    for b in range(B):
        L = int(seq_lens[b].item())
        if L <= 0:
            continue
        pos = torch.arange(L, device=q_nope.device)
        pages = page_table[b, pos // ps].long()
        offs = (pos % ps).long()
        c = ckv_cache[pages, offs].float()
        kp = kpe_cache[pages, offs].float()
        qn = q_nope[b].float()
        qp = q_pe[b].float()
        scores = (qn @ c.t() + qp @ kp.t()) * sm_scale
        probs = torch.softmax(scores, dim=-1)
        out[b] = (probs @ c).to(torch.bfloat16)
    return out

def roofline_us(B, H, seq_lens):
    tot_t = float(seq_lens.clamp(min=0).sum().item())
    bytes_rw = (B * H * (512 + 64 + 512) + tot_t * (512 + 64)) * 2.0
    flops = 2.0 * tot_t * H * (512 + 64 + 512)
    return max(bytes_rw / HBM_PEAK_BPS, flops / CUBE_PEAK_FLOPS) * 1e6

def bench_us(fn, warmup=3, iters=10):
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
    sm_scale = 1.0 / math.sqrt(192.0)
    cases = [
        ("decode_b4_h32_s512_ps16",   4,  32,  512, 16),
        ("decode_b8_h64_s1024_ps16",  8,  64, 1024, 16),
        ("decode_b4_h128_s1024_ps32", 4, 128, 1024, 32),
    ]
    if args.profile:
        B, H, max_s, ps = 8, 64, 1024, 16
        mp = max_s // ps
        np_ = B * mp + 16
        qn = (torch.randn(B, H, 512, device=dev) * 0.15).to(torch.bfloat16)
        qp = (torch.randn(B, H, 64, device=dev) * 0.2).to(torch.bfloat16)
        ck = (torch.randn(np_, ps, 512, device=dev) * 0.15).to(torch.bfloat16)
        kp = (torch.randn(np_, ps, 64, device=dev) * 0.2).to(torch.bfloat16)
        pt = torch.randperm(np_, device=dev, dtype=torch.int32)[:B*mp].view(B, mp).contiguous()
        sl = torch.linspace(max_s // 2, max_s, B, device=dev).to(torch.int32)
        for _ in range(3): mla_paged_decode_absorbed(qn, qp, ck, kp, pt, sl, sm_scale)
        torch.npu.synchronize()
        return

    sps, haps = [], []
    for idx, (name, B, H, max_s, ps) in enumerate(cases):
        torch.manual_seed(201 + idx)
        mp = (max_s + ps - 1) // ps
        np_ = B * mp + 16
        qn = (torch.randn(B, H, 512, device=dev) * 0.15).to(torch.bfloat16)
        qp = (torch.randn(B, H, 64, device=dev) * 0.2).to(torch.bfloat16)
        ck = (torch.randn(np_, ps, 512, device=dev) * 0.15).to(torch.bfloat16)
        kp = (torch.randn(np_, ps, 64, device=dev) * 0.2).to(torch.bfloat16)
        pt = torch.randperm(np_, device=dev, dtype=torch.int32)[:B*mp].view(B, mp).contiguous()
        sl = torch.linspace(max_s // 2, max_s, B, device=dev).to(torch.int32)
        y_ref = ref_eager(qn, qp, ck, kp, pt, sl, sm_scale)
        y_op = mla_paged_decode_absorbed(qn, qp, ck, kp, pt, sl, sm_scale)
        torch.npu.synchronize()
        rel_l2 = ((y_op.float() - y_ref.float()).norm() / y_ref.float().norm().clamp_min(1e-8)).item()
        ok = torch.allclose(y_op.float(), y_ref.float(), atol=1.5e-2, rtol=2.5e-2) and rel_l2 <= 1e-2
        t_op = bench_us(lambda: mla_paged_decode_absorbed(qn, qp, ck, kp, pt, sl, sm_scale))
        t_eg = bench_us(lambda: ref_eager(qn, qp, ck, kp, pt, sl, sm_scale))
        roof = roofline_us(B, H, sl)
        sp = t_eg / t_op
        hap = min(100.0, roof / t_op * 100.0)
        sps.append(sp); haps.append(hap)
        print(f"[DEV] {name:28s} | ok={ok} (rel_l2={rel_l2:.2e}) | op={t_op:8.1f}us eager={t_eg:8.1f}us | {sp:6.2f}x | HAP={hap:5.2f}%")
    print(f"[DEV] Geomean speedup={math.exp(sum(math.log(x) for x in sps)/len(sps)):.3f}x | Geomean HAP={math.exp(sum(math.log(max(x,1e-6)) for x in haps)/len(haps)):.2f}%")

if __name__ == "__main__":
    main()
