import json, math, sys, time
import torch, torch_npu
sys.path.insert(0, "/workspace")
from solution import kmer_minimizer_minhash

HBM_PEAK_BPS = 1.6e12
VEC_OPS_PEAK = 9.2e12

def ref_eager(seqs_packed, k=31, w=19):
    B, L_bytes = seqs_packed.shape
    L = L_bytes * 4
    s = seqs_packed.to(torch.int64)
    bases = torch.stack([s & 3, (s >> 2) & 3, (s >> 4) & 3, (s >> 6) & 3], dim=-1).reshape(B, L)
    n_kmer = L - k + 1
    mask = (1 << (2 * k)) - 1
    fwd = torch.zeros((B, n_kmer), dtype=torch.int64, device=seqs_packed.device)
    rev = torch.zeros((B, n_kmer), dtype=torch.int64, device=seqs_packed.device)
    for t in range(k):
        b_slice = bases[:, t:t + n_kmer]
        fwd = (fwd << 2) | b_slice
        rev = rev | ((b_slice ^ 3) << (2 * t))
    canon = torch.minimum(fwd, rev)
    h = (~canon + (canon << 21)) & mask
    h = h ^ (h >> 24)
    h = ((h + (h << 3)) + (h << 8)) & mask
    h = h ^ (h >> 14)
    h = ((h + (h << 2)) + (h << 4)) & mask
    h = h ^ (h >> 28)
    h = (h + (h << 31)) & mask

    n_win = n_kmer - w + 1
    best_h = h[:, :n_win].clone()
    best_p = torch.arange(n_win, device=seqs_packed.device, dtype=torch.int32).unsqueeze(0).expand(B, n_win).clone()
    for d in range(1, w):
        cand = h[:, d:d + n_win]
        better = cand < best_h
        best_h = torch.where(better, cand, best_h)
        best_p = torch.where(better, torch.arange(d, d + n_win, device=seqs_packed.device, dtype=torch.int32).unsqueeze(0), best_p)
    return best_h, best_p

def roofline_us(B, L_bytes, k, w):
    L = L_bytes * 4
    n_kmer = L - k + 1
    n_win = n_kmer - w + 1
    bytes_rw = B * (L_bytes + n_win * 12)
    ops = B * n_kmer * 24.0
    return max(bytes_rw / HBM_PEAK_BPS, ops / VEC_OPS_PEAK) * 1e6

def bench_us(fn, warmup=3, iters=10):
    for _ in range(warmup): fn()
    torch.npu.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters): fn()
    torch.npu.synchronize()
    return (time.perf_counter() - t0) / iters * 1e6

def main():
    dev = torch.device("npu:0")
    cases = [
        ("reads_64x1024",   64,  256, 31, 19),
        ("reads_128x2048", 128,  512, 31, 19),
        ("reads_256x4096", 256, 1024, 31, 19),
    ]
    sps, haps = [], []
    for idx, (name, B, Lb, k, w) in enumerate(cases):
        torch.manual_seed(1000 + idx)
        x = torch.randint(0, 256, (B, Lb), dtype=torch.uint8, device=dev)
        rh, rp = ref_eager(x, k, w)
        oh, op = kmer_minimizer_minhash(x, k, w)
        torch.npu.synchronize()
        assert torch.equal(oh, rh) and torch.equal(op, rp), f"Mismatch in {name}"
        t_op = bench_us(lambda: kmer_minimizer_minhash(x, k, w))
        t_eg = bench_us(lambda: ref_eager(x, k, w), warmup=2, iters=5)
        roof = roofline_us(B, Lb, k, w)
        sp = t_eg / t_op
        hap = min(100.0, roof / t_op * 100.0)
        sps.append(sp); haps.append(hap)
        print(f"{name:18s} | op={t_op:8.2f} us | eager={t_eg:9.2f} us | sp={sp:6.2f}x | roof={roof:6.2f} us | HAP={hap:5.2f}%")
    print(f"Geomean speedup={math.exp(sum(math.log(x) for x in sps)/len(sps)):.2f}x | Geomean HAP={math.exp(sum(math.log(max(x,1e-6)) for x in haps)/len(haps)):.2f}%")

if __name__ == "__main__":
    main()
