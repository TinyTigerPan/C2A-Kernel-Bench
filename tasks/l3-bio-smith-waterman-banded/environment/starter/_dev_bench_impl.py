import argparse, math, time
import torch, torch_npu
from solution import smith_waterman_banded

HBM_PEAK_BPS = 1.6e12
VEC_FP32_PEAK_FLOPS = 9.2e12

def make_dna(B, L, seed, dev):
    g = torch.Generator(device="cpu").manual_seed(seed)
    q = torch.randint(0, 4, (B, L), generator=g, dtype=torch.uint8)
    t = q.clone()
    mut = torch.rand((B, L), generator=g) < 0.22
    rand_b = torch.randint(0, 4, (B, L), generator=g, dtype=torch.uint8)
    t = torch.where(mut, rand_b, t)
    for b in range(0, B, 2):
        sh = (b % 5) + 1
        if sh < L:
            t[b, sh:] = t[b, :-sh].clone()
    return q.to(dev).contiguous(), t.to(dev).contiguous()

def ref_eager(query, target, match_score=2, mismatch_pen=-3, gap_open=-5, gap_ext=-1, band_w=32):
    B, L = query.shape
    device = query.device
    if B == 0:
        return torch.empty((0,), dtype=torch.int32, device=device), torch.empty((0, 2), dtype=torch.int32, device=device)
    W_pad = 2 * band_w + 3
    H_d2 = torch.zeros((B, W_pad), dtype=torch.int32, device=device)
    H_d1 = torch.zeros((B, W_pad), dtype=torch.int32, device=device)
    E_d1 = torch.zeros((B, W_pad), dtype=torch.int32, device=device)
    F_d1 = torch.zeros((B, W_pad), dtype=torch.int32, device=device)
    best_key = torch.zeros((B,), dtype=torch.int64, device=device)
    for d in range(2, 2 * L + 1):
        i_min = max(1, (d - band_w + 1) // 2, d - L)
        i_max = min(L, (d + band_w) // 2, d - 1)
        if i_min > i_max:
            H_d2, H_d1 = H_d1, torch.zeros_like(H_d1)
            E_d1 = torch.zeros_like(E_d1); F_d1 = torch.zeros_like(F_d1)
            continue
        i_vec = torch.arange(i_min, i_max + 1, device=device, dtype=torch.long)
        j_vec = d - i_vec
        k_vec = i_vec - j_vec + (band_w + 1)
        sub = torch.where(query[:, i_vec - 1] == target[:, j_vec - 1], match_score, mismatch_pen).to(torch.int32)
        e_cur = torch.maximum(H_d1[:, k_vec + 1] + gap_open, E_d1[:, k_vec + 1] + gap_ext).clamp(min=0)
        f_cur = torch.maximum(H_d1[:, k_vec - 1] + gap_open, F_d1[:, k_vec - 1] + gap_ext).clamp(min=0)
        h_cur = torch.maximum(torch.maximum(H_d2[:, k_vec] + sub, e_cur), f_cur).clamp(min=0)
        H_new = torch.zeros_like(H_d1); E_new = torch.zeros_like(E_d1); F_new = torch.zeros_like(F_d1)
        H_new[:, k_vec] = h_cur; E_new[:, k_vec] = e_cur; F_new[:, k_vec] = f_cur
        H_d2, H_d1, E_d1, F_d1 = H_d1, H_new, E_new, F_new
        key = (h_cur.to(torch.int64) << 32) | ((L + 1 - i_vec).unsqueeze(0) << 16) | (L + 1 - j_vec).unsqueeze(0)
        key = torch.where(h_cur > 0, key, torch.zeros_like(key))
        best_key = torch.maximum(best_key, key.max(dim=1).values)
    max_score = (best_key >> 32).to(torch.int32)
    pos_mask = max_score > 0
    best_i = torch.where(pos_mask, (L + 1 - ((best_key >> 16) & 0xFFFF)).to(torch.int32), torch.zeros_like(max_score))
    best_j = torch.where(pos_mask, (L + 1 - (best_key & 0xFFFF)).to(torch.int32), torch.zeros_like(max_score))
    return max_score, torch.stack([best_i, best_j], dim=-1)

def roofline_us(B, L, W):
    bytes_rw = 2.0 * B * L + 12.0 * B
    cells = B * (L * (2 * W + 1) - W * (W + 1))
    ops = cells * 12.0
    return max(bytes_rw / HBM_PEAK_BPS, ops / VEC_FP32_PEAK_FLOPS) * 1e6

def bench_us(fn, warmup=4, iters=12):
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
        ("dna_short_b512_l128_w32",  512, 128, 32),
        ("dna_med_b1024_l256_w32",  1024, 256, 32),
        ("dna_long_b512_l512_w32",   512, 512, 32),
    ]
    if args.profile:
        q, t = make_dna(1024, 256, 42, dev)
        for _ in range(5): smith_waterman_banded(q, t, 2, -3, -5, -1, 32)
        torch.npu.synchronize()
        return
    sps, haps = [], []
    for idx, (name, B, L, W) in enumerate(cases):
        q, t = make_dna(B, L, 42 + idx, dev)
        sr, pr = ref_eager(q, t, 2, -3, -5, -1, W)
        so, po = smith_waterman_banded(q, t, 2, -3, -5, -1, W)
        torch.npu.synchronize()
        ok = torch.equal(so, sr) and torch.equal(po, pr)
        t_op = bench_us(lambda: smith_waterman_banded(q, t, 2, -3, -5, -1, W))
        t_eg = bench_us(lambda: ref_eager(q, t, 2, -3, -5, -1, W), warmup=1, iters=3)
        roof = roofline_us(B, L, W)
        sp = t_eg / t_op
        hap = min(100.0, roof / t_op * 100.0)
        sps.append(sp); haps.append(hap)
        print(f"[DEV] {name:28s} | ok={ok} | op={t_op:8.2f}us eager={t_eg:10.2f}us | {sp:7.2f}x | HAP={hap:5.1f}% (roof={roof:.1f}us)")
    print(f"[DEV] Geomean speedup={math.exp(sum(math.log(x) for x in sps)/len(sps)):.3f}x | Geomean HAP={math.exp(sum(math.log(max(x,1e-6)) for x in haps)/len(haps)):.1f}%")

if __name__ == "__main__":
    main()
