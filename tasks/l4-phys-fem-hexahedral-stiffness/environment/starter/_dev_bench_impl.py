import argparse, math, time, torch, torch_npu
from solution import fem_hexahedral_stiffness

HBM_PEAK_BPS = 1.6e12
VEC_FP32_PEAK_FLOPS = 9.2e12

def make_fem_inputs(E, P, Q, seed, dev):
    g = torch.Generator(device="cpu").manual_seed(seed)
    u_elem = torch.randn((E, P, P, P), generator=g, dtype=torch.float32) * 0.5
    B_1d = torch.randn((Q, P), generator=g, dtype=torch.float32) * (1.0 / math.sqrt(P))
    D_1d = torch.randn((Q, P), generator=g, dtype=torch.float32) * (1.0 / math.sqrt(P))
    q_data = torch.empty((E, Q, Q, Q, 6), dtype=torch.float32)
    q_data[..., 0] = 1.0 + 0.3 * torch.rand((E, Q, Q, Q), generator=g)
    q_data[..., 3] = 1.0 + 0.3 * torch.rand((E, Q, Q, Q), generator=g)
    q_data[..., 5] = 1.0 + 0.3 * torch.rand((E, Q, Q, Q), generator=g)
    q_data[..., 1] = 0.15 * (torch.rand((E, Q, Q, Q), generator=g) - 0.5)
    q_data[..., 2] = 0.15 * (torch.rand((E, Q, Q, Q), generator=g) - 0.5)
    q_data[..., 4] = 0.15 * (torch.rand((E, Q, Q, Q), generator=g) - 0.5)
    return u_elem.to(dev).contiguous(), B_1d.to(dev).contiguous(), D_1d.to(dev).contiguous(), q_data.to(dev).contiguous()

def ref_eager(u_elem, B_1d, D_1d, q_data):
    uB = torch.einsum("eabc,kc->eabk", u_elem, B_1d)
    uD = torch.einsum("eabc,kc->eabk", u_elem, D_1d)
    uBB = torch.einsum("eabk,jb->eajk", uB, B_1d)
    uDB = torch.einsum("eabk,jb->eajk", uB, D_1d)
    uBD = torch.einsum("eabk,jb->eajk", uD, B_1d)
    du_dr = torch.einsum("eajk,ia->eijk", uBB, D_1d)
    du_ds = torch.einsum("eajk,ia->eijk", uDB, B_1d)
    du_dt = torch.einsum("eajk,ia->eijk", uBD, B_1d)
    f_r = q_data[..., 0] * du_dr + q_data[..., 1] * du_ds + q_data[..., 2] * du_dt
    f_s = q_data[..., 1] * du_dr + q_data[..., 3] * du_ds + q_data[..., 4] * du_dt
    f_t = q_data[..., 2] * du_dr + q_data[..., 4] * du_ds + q_data[..., 5] * du_dt
    t0 = torch.einsum("eijk,ia->eajk", f_r, D_1d)
    t1 = torch.einsum("eijk,ia->eajk", f_s, B_1d)
    t2 = torch.einsum("eijk,ia->eajk", f_t, B_1d)
    sB = torch.einsum("eajk,jb->eabk", t0, B_1d) + torch.einsum("eajk,jb->eabk", t1, D_1d)
    sD = torch.einsum("eajk,jb->eabk", t2, B_1d)
    return torch.einsum("eabk,kc->eabc", sB, B_1d) + torch.einsum("eabk,kc->eabc", sD, D_1d)

def roofline_us(E, P, Q):
    bytes_rw = (E * (2 * P**3 + 6 * Q**3) + 2 * Q * P) * 4.0
    flops_elem = 2.0 * (2*P*P*Q*P + 3*P*Q*Q*P + 3*Q*Q*Q*P + 3*P*Q*Q*Q + 3*P*P*Q*Q + 2*P*P*P*Q) + 15.0 * Q**3
    return max(bytes_rw / HBM_PEAK_BPS, E * flops_elem / VEC_FP32_PEAK_FLOPS) * 1e6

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
        ("fem_e512_p5_q5",  512,  5, 5),
        ("fem_e2048_p5_q5", 2048, 5, 5),
        ("fem_e4096_p5_q6", 4096, 5, 6),
    ]
    if args.profile:
        inp = make_fem_inputs(4096, 5, 6, 42, dev)
        for _ in range(4): fem_hexahedral_stiffness(*inp)
        torch.npu.synchronize()
        return
    for idx, (name, E, P, Q) in enumerate(cases):
        inp = make_fem_inputs(E, P, Q, 2026 + idx, dev)
        vr = ref_eager(*inp)
        vo = fem_hexahedral_stiffness(*inp)
        torch.npu.synchronize()
        err = (vo - vr).abs().max().item()
        t_op = bench_us(lambda: fem_hexahedral_stiffness(*inp))
        t_eg = bench_us(lambda: ref_eager(*inp), warmup=3, iters=10)
        roof = roofline_us(E, P, Q)
        print(f"{name:18s} err={err:.2e} op={t_op:8.2f}us eager={t_eg:8.2f}us sp={t_eg/t_op:6.2f}x HAP={min(100.0, roof/t_op*100):5.2f}%")

if __name__ == "__main__":
    main()
