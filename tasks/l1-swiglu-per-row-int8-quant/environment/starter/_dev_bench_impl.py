import argparse, math, time, torch, torch_npu
from solution import swiglu_per_row_int8_quant

HBM_PEAK_BPS = 1.6e12

def ref_eager(gate_up):
    D = gate_up.shape[-1] // 2
    gate = gate_up[:, :D].float()
    up = gate_up[:, D:].float()
    act = (gate * torch.sigmoid(gate)) * up
    scale = act.abs().amax(dim=-1).clamp(min=1e-6) / 127.0
    q = torch.round(act / scale.unsqueeze(-1)).clamp(-127, 127).to(torch.int8)
    return q, scale

def roofline_us(M, D):
    bytes_rw = 5.0 * M * D + 4.0 * M
    return (bytes_rw / HBM_PEAK_BPS) * 1e6

def bench_us(fn, warmup=10, iters=30):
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
        ("decode_m16_d4096",     16, 4096),
        ("prefill_m512_d4096",  512, 4096),
        ("prefill_m2048_d8192", 2048, 8192),
    ]
    if args.profile:
        M, D = 2048, 8192
        gu = torch.randn(M, 2 * D, dtype=torch.bfloat16, device=dev) * 0.5
        for _ in range(5): swiglu_per_row_int8_quant(gu)
        torch.npu.synchronize()
        return

    sps, haps = [], []
    for name, M, D in cases:
        torch.manual_seed(42)
        gu = torch.randn(M, 2 * D, dtype=torch.bfloat16, device=dev) * 0.5
        q_ref, s_ref = ref_eager(gu)
        q_op, s_op = swiglu_per_row_int8_quant(gu)
        torch.npu.synchronize()
        dq = (q_op.int() - q_ref.int()).abs().max().item()
        ds = (s_op.float() - s_ref.float()).abs().max().item()
        ok = dq <= 1 and torch.allclose(s_op.float(), s_ref.float(), atol=1e-4, rtol=1e-3)
        t_op = bench_us(lambda: swiglu_per_row_int8_quant(gu), warmup=8, iters=25)
        t_eg = bench_us(lambda: ref_eager(gu), warmup=5, iters=15)
        roof = roofline_us(M, D)
        sp = t_eg / t_op
        hap = min(100.0, roof / t_op * 100.0)
        sps.append(sp); haps.append(hap)
        print(f"[DEV] {name:24s} | ok={ok} dq={dq} ds={ds:.2e} | op={t_op:8.2f}us eager={t_eg:8.2f}us | {sp:6.2f}x | HAP={hap:5.1f}% (roof={roof:.1f}us)")
    print(f"[DEV] Geomean speedup={math.exp(sum(math.log(x) for x in sps)/len(sps)):.3f}x | Geomean HAP={math.exp(sum(math.log(max(x,1e-6)) for x in haps)/len(haps)):.1f}%")

if __name__ == "__main__":
    main()
