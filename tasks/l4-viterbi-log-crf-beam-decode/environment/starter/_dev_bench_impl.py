import math, time, sys
import torch, torch_npu
sys.path.insert(0, "/workspace")
from solution import viterbi_log_crf_decode

HBM_PEAK_BPS = 1.6e12

def ref_viterbi(trans_scores, init_scores):
    B, T, S, K = trans_scores.shape
    stride = S >> 2
    dev = trans_scores.device
    scores = init_scores.clone()
    bps = torch.empty((B, T, S), dtype=torch.int64, device=dev)
    for t in range(T):
        sc4 = scores.view(B, 4, stride, 1)
        tr4 = trans_scores[:, t].view(B, 4, stride, 4)
        cand = (sc4 + tr4).view(B, 4, S)
        scores, bp = cand.max(dim=1)
        bps[:, t] = bp
    best_score, cur_s = scores.max(dim=-1)
    best_path = torch.empty((B, T), dtype=torch.int32, device=dev)
    ar_b = torch.arange(B, device=dev)
    for t in range(T - 1, -1, -1):
        best_path[:, t] = (cur_s & 3).to(torch.int32)
        r = bps[ar_b, t, cur_s]
        cur_s = (cur_s >> 2) + r * stride
    return best_path, best_score

def roofline_us(B, T, S):
    bytes_rw = (B * T * S * 4 + B * S + B * T + B) * 4
    return (bytes_rw / HBM_PEAK_BPS) * 1e6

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
        ("viterbi_b32_t256_s256",   32, 256,  256),
        ("viterbi_b40_t512_s256",   40, 512,  256),
        ("viterbi_b40_t256_s1024",  40, 256, 1024),
    ]
    sps, haps = [], []
    for i, (name, B, T, S) in enumerate(cases):
        torch.manual_seed(4400 + i)
        trans = torch.randn(B, T, S, 4, dtype=torch.float32, device=dev)
        init = torch.randn(B, S, dtype=torch.float32, device=dev)
        r_path, r_sc = ref_viterbi(trans, init)
        g_path, g_sc = viterbi_log_crf_decode(trans, init)
        torch.npu.synchronize()
        p_ok = torch.equal(g_path, r_path)
        err = (g_sc - r_sc).abs().max().item()
        ok = p_ok and err < 1e-3
        t_op = bench_us(lambda: viterbi_log_crf_decode(trans, init), 3, 10)
        t_eg = bench_us(lambda: ref_viterbi(trans, init), 1, 3)
        roof = roofline_us(B, T, S)
        sp = t_eg / t_op
        hap = min(100.0, roof / t_op * 100.0)
        sps.append(sp); haps.append(hap)
        print(f"[DEV] {name:26s} | ok={ok} (err={err:.2e}) | op={t_op:8.1f}us eager={t_eg:9.1f}us | {sp:6.2f}x | HAP={hap:5.2f}% (roof={roof:.1f}us)")
    print(f"[DEV] Geomean speedup={math.exp(sum(math.log(x) for x in sps)/len(sps)):.3f}x | Geomean HAP={math.exp(sum(math.log(max(x,1e-6)) for x in haps)/len(haps)):.2f}%")

if __name__ == "__main__":
    main()
