import argparse
import math
import time
import torch
import torch_npu  # noqa: F401
from solution import batched_jacobi_9pt_residual

HBM_PEAK_BPS = 1.6e12


def ref_eager(u, rhs, omega=0.8):
    u_new = u.clone()
    if u.size(1) >= 3 and u.size(2) >= 3:
        card = u[:, :-2, 1:-1] + u[:, 2:, 1:-1] + u[:, 1:-1, :-2] + u[:, 1:-1, 2:]
        diag = u[:, :-2, :-2] + u[:, :-2, 2:] + u[:, 2:, :-2] + u[:, 2:, 2:]
        u_jac = (4.0 * card + diag + rhs[:, 1:-1, 1:-1]) * 0.05
        u_new[:, 1:-1, 1:-1] = (1.0 - omega) * u[:, 1:-1, 1:-1] + omega * u_jac
    diff = u_new - u
    res_l2 = torch.sqrt((diff * diff).sum(dim=(1, 2)))
    return u_new, res_l2


def roofline_us(B, H, W):
    # Read u + rhs, write u_new + res_l2
    bytes_rw = (3.0 * float(B) * H * W + float(B)) * 4.0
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
        u = torch.randn((16, 512, 512), dtype=torch.float32, device=dev)
        rhs = torch.randn((16, 512, 512), dtype=torch.float32, device=dev) * 0.5
        for _ in range(5):
            batched_jacobi_9pt_residual(u, rhs, 0.8)
        torch.npu.synchronize()
        return

    cases = [
        ("cfd_b16_128x128",  16,  128,  128, 0.8),
        ("cfd_b16_512x512",  16,  512,  512, 0.8),
        ("cfd_b32_512x512",  32,  512,  512, 0.8),
    ]
    sps, haps = [], []
    all_ok = True
    for idx, (name, B, H, W, omega) in enumerate(cases):
        torch.manual_seed(300 + idx)
        u = torch.randn((B, H, W), dtype=torch.float32, device=dev)
        rhs = torch.randn((B, H, W), dtype=torch.float32, device=dev) * 0.5
        ru, rr = ref_eager(u, rhs, omega)
        ou, or_ = batched_jacobi_9pt_residual(u, rhs, omega)
        torch.npu.synchronize()
        du = (ou - ru).abs().max().item()
        dr = (or_ - rr).abs().max().item()
        ok = torch.allclose(ou, ru, atol=1e-4, rtol=1e-4) and torch.allclose(or_, rr, atol=1e-3, rtol=1e-4)
        all_ok = all_ok and ok
        t_op = bench_us(lambda: batched_jacobi_9pt_residual(u, rhs, omega), warmup=8, iters=25)
        t_eg = bench_us(lambda: ref_eager(u, rhs, omega), warmup=5, iters=15)
        roof = roofline_us(B, H, W)
        sp = t_eg / t_op
        hap = min(100.0, roof / t_op * 100.0)
        sps.append(sp)
        haps.append(hap)
        print(f"[DEV] {name:20s} | ok={ok} du={du:.2e} dr={dr:.2e} | op={t_op:8.2f}us eager={t_eg:8.2f}us | {sp:6.2f}x | HAP={hap:5.1f}% (roof={roof:.1f}us)")
    gm_sp = math.exp(sum(math.log(x) for x in sps) / len(sps))
    gm_hap = math.exp(sum(math.log(max(x, 1e-6)) for x in haps) / len(haps))
    print(f"[DEV] Geomean speedup={gm_sp:.3f}x | Geomean HAP={gm_hap:.1f}%")
    if not all_ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
