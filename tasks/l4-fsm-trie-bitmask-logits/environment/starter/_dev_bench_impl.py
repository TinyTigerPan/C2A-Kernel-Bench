import math, time, sys
import torch, torch_npu
sys.path.insert(0, "/workspace")
from solution import fsm_bitmask_top_p_probs

HBM_PEAK_BPS = 1.6e12

def ref_fsm(logits, bitmask, top_p, temperature):
    B, V = logits.shape
    dev = logits.device
    shifts = torch.arange(32, device=dev, dtype=torch.int32).view(1, 1, 32)
    bm_exp = bitmask.unsqueeze(-1).expand(B, bitmask.shape[1], 32).contiguous()
    sh_exp = shifts.expand_as(bm_exp).contiguous()
    bits = (torch.bitwise_right_shift(bm_exp, sh_exp) & 1).reshape(B, -1)[:, :V].bool()
    scaled = torch.where(bits, logits / temperature, torch.full_like(logits, float("-inf")))
    any_ok = bits.any(dim=-1, keepdim=True)
    safe = torch.where(any_ok, scaled, torch.zeros_like(scaled))
    p = torch.softmax(safe, dim=-1)
    p = torch.where(bits, p, torch.zeros_like(p))
    sorted_p, _ = torch.sort(p, dim=-1, descending=True)
    cs = torch.cumsum(sorted_p, dim=-1)
    hit = cs >= top_p
    k_idx = torch.where(hit.any(dim=-1), hit.int().argmax(dim=-1), torch.full((B,), V - 1, device=dev))
    tau = sorted_p.gather(-1, k_idx.unsqueeze(-1))
    kept = torch.where((p >= tau) & bits & (p > 0.0), p, torch.zeros_like(p))
    denom = kept.sum(dim=-1, keepdim=True)
    return torch.where(denom > 0.0, kept / denom.clamp(min=1e-30), torch.zeros_like(kept))

def roofline_us(B, V):
    bm_stride = (V + 31) // 32
    bytes_rw = (B * V * 2 + B * bm_stride) * 4
    return (bytes_rw / HBM_PEAK_BPS) * 1e6

def bench_us(fn, warmup=3, iters=12):
    for _ in range(warmup): fn()
    torch.npu.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters): fn()
    torch.npu.synchronize()
    return (time.perf_counter() - t0) / iters * 1e6

def main():
    dev = torch.device("npu:0")
    cases = [
        ("bitmask_b16_v32768_p090",   16,  32768, 0.90, 1.0),
        ("bitmask_b32_v65536_p095",   32,  65536, 0.95, 0.8),
        ("bitmask_b64_v131072_p090",  64, 131072, 0.90, 1.2),
    ]
    sps, haps = [], []
    for i, (name, B, V, top_p, temp) in enumerate(cases):
        torch.manual_seed(4300 + i)
        logits = torch.randn(B, V, dtype=torch.float32, device=dev) * 2.5
        bm_stride = (V + 31) // 32
        raw_mask = (torch.rand(B, bm_stride, 32, device=dev) < 0.20).to(torch.int32)
        shifts = torch.arange(32, device=dev, dtype=torch.int32).view(1, 1, 32).expand_as(raw_mask).contiguous()
        bitmask = torch.bitwise_left_shift(raw_mask, shifts).sum(dim=-1).to(torch.int32)
        ref = ref_fsm(logits, bitmask, top_p, temp)
        got = fsm_bitmask_top_p_probs(logits, bitmask, top_p, temp)
        torch.npu.synchronize()
        err = (got - ref).abs().max().item()
        ok = err < 1e-4
        t_op = bench_us(lambda: fsm_bitmask_top_p_probs(logits, bitmask, top_p, temp))
        t_eg = bench_us(lambda: ref_fsm(logits, bitmask, top_p, temp))
        roof = roofline_us(B, V)
        sp = t_eg / t_op
        hap = min(100.0, roof / t_op * 100.0)
        sps.append(sp); haps.append(hap)
        print(f"[DEV] {name:28s} | ok={ok} (err={err:.2e}) | op={t_op:8.1f}us eager={t_eg:8.1f}us | {sp:6.2f}x | HAP={hap:5.2f}% (roof={roof:.1f}us)")
    print(f"[DEV] Geomean speedup={math.exp(sum(math.log(x) for x in sps)/len(sps)):.3f}x | Geomean HAP={math.exp(sum(math.log(max(x,1e-6)) for x in haps)/len(haps)):.2f}%")

if __name__ == "__main__":
    main()
