import argparse, math, time, torch, torch_npu
from solution import quantum_statevector_2q_gate

HBM_PEAK_BPS = 1.6e12
VEC_FP32_PEAK_FLOPS = 9.2e12

def make_qsv_inputs(n, seed, dev):
    g = torch.Generator(device="cpu").manual_seed(seed)
    N = 1 << n
    sv_re = torch.randn((N,), generator=g, dtype=torch.float32)
    sv_im = torch.randn((N,), generator=g, dtype=torch.float32)
    norm = torch.sqrt((sv_re * sv_re + sv_im * sv_im).sum()).clamp(min=1e-12)
    sv_re = sv_re / norm
    sv_im = sv_im / norm
    A = torch.complex(
        torch.randn((4, 4), generator=g, dtype=torch.float32),
        torch.randn((4, 4), generator=g, dtype=torch.float32),
    )
    Q_mat, _ = torch.linalg.qr(A)
    return sv_re.to(dev).contiguous(), sv_im.to(dev).contiguous(), Q_mat.real.to(dev).contiguous(), Q_mat.imag.to(dev).contiguous()

def ref_eager(sv_re, sv_im, gate_re, gate_im, target0, target1, ctrl_mask):
    dev = sv_re.device
    N = sv_re.numel()
    q = torch.arange(N >> 2, device=dev, dtype=torch.long)
    m0_lo = (1 << target0) - 1
    tmp = ((q & ~m0_lo) << 1) | (q & m0_lo)
    m1_lo = (1 << target1) - 1
    base = ((tmp & ~m1_lo) << 1) | (tmp & m1_lo)
    m0 = 1 << target0
    m1 = 1 << target1
    idx = torch.stack([base, base | m0, base | m1, base | m0 | m1], dim=1)
    sr = sv_re[idx]; si = sv_im[idx]
    or_v = sr @ gate_re.t() - si @ gate_im.t()
    oi_v = sr @ gate_im.t() + si @ gate_re.t()
    ctrl = ((base & ctrl_mask) == ctrl_mask).unsqueeze(1)
    or_v = torch.where(ctrl, or_v, sr)
    oi_v = torch.where(ctrl, oi_v, si)
    out_re = torch.empty_like(sv_re); out_im = torch.empty_like(sv_im)
    out_re[idx] = or_v; out_im[idx] = oi_v
    return out_re, out_im

def roofline_us(n):
    N = 1 << n
    bytes_rw = N * 4 * 4.0  # read re+im, write re+im
    flops = (N >> 2) * 120.0
    return max(bytes_rw / HBM_PEAK_BPS, flops / VEC_FP32_PEAK_FLOPS) * 1e6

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
        ("qsv_n16_t0_t1_c0",  16, 0,  1, 0),
        ("qsv_n18_t2_t11_c2", 18, 2, 11, (1 << 5) | (1 << 14)),
        ("qsv_n20_t4_t15_c3", 20, 4, 15, (1 << 0) | (1 << 7) | (1 << 18)),
    ]
    if args.profile:
        sr, si, gr, gi = make_qsv_inputs(20, 42, dev)
        for _ in range(4): quantum_statevector_2q_gate(sr, si, gr, gi, 4, 15, (1<<0)|(1<<7)|(1<<18))
        torch.npu.synchronize()
        return
    for idx, (name, n, t0, t1, cm) in enumerate(cases):
        sr, si, gr, gi = make_qsv_inputs(n, 3036 + idx, dev)
        rr, ri = ref_eager(sr, si, gr, gi, t0, t1, cm)
        orr, ori = quantum_statevector_2q_gate(sr, si, gr, gi, t0, t1, cm)
        torch.npu.synchronize()
        err = max((orr - rr).abs().max().item(), (ori - ri).abs().max().item())
        t_op = bench_us(lambda: quantum_statevector_2q_gate(sr, si, gr, gi, t0, t1, cm))
        t_eg = bench_us(lambda: ref_eager(sr, si, gr, gi, t0, t1, cm), warmup=3, iters=10)
        roof = roofline_us(n)
        print(f"{name:18s} err={err:.2e} op={t_op:8.2f}us eager={t_eg:8.2f}us sp={t_eg/t_op:6.2f}x HAP={min(100.0, roof/t_op*100):5.2f}%")

if __name__ == "__main__":
    main()
