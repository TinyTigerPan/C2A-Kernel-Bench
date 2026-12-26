import argparse, math, time, torch, torch_npu
from solution import cryoem_fourier_slice_insert

HBM_PEAK_BPS = 1.6e12
VEC_FP32_PEAK_FLOPS = 9.2e12

def ref_eager(vol_re, vol_im, rot_mats, ctf, kb_alpha=4.0):
    B = rot_mats.size(0)
    D = vol_re.size(0)
    S = ctf.size(1)
    dev = vol_re.device
    coords = torch.arange(S, dtype=torch.float32, device=dev) - 0.5 * S
    fv, fu = torch.meshgrid(coords, coords, indexing="ij")
    px = rot_mats[:, 0, 0].view(B, 1, 1) * fu + rot_mats[:, 0, 1].view(B, 1, 1) * fv + 0.5 * D
    py = rot_mats[:, 1, 0].view(B, 1, 1) * fu + rot_mats[:, 1, 1].view(B, 1, 1) * fv + 0.5 * D
    pz = rot_mats[:, 2, 0].view(B, 1, 1) * fu + rot_mats[:, 2, 1].view(B, 1, 1) * fv + 0.5 * D
    ix0 = torch.floor(px + 0.5).long()
    iy0 = torch.floor(py + 0.5).long()
    iz0 = torch.floor(pz + 0.5).long()

    a2 = kb_alpha * kb_alpha
    denom = a2 * (0.25 + a2 * (1.0/64.0 + a2 * (1.0/2304.0)))
    def kb1d(delta):
        r = delta / 1.5
        arg = torch.clamp(1.0 - r * r, min=0.0)
        t2 = a2 * arg
        return (t2 * (0.25 + t2 * (1.0/64.0 + t2 * (1.0/2304.0)))) / denom

    acc_re = torch.zeros((B, S, S), dtype=torch.float32, device=dev)
    acc_im = torch.zeros((B, S, S), dtype=torch.float32, device=dev)
    v_re_flat = vol_re.reshape(-1)
    v_im_flat = vol_im.reshape(-1)
    for dz in (-1, 0, 1):
        gz = iz0 + dz
        mz = (gz >= 0) & (gz < D)
        wz = kb1d(pz - gz.float())
        gz_c = gz.clamp(0, D - 1)
        for dy in (-1, 0, 1):
            gy = iy0 + dy
            mzy = mz & (gy >= 0) & (gy < D)
            wzy = wz * kb1d(py - gy.float())
            gy_c = gy.clamp(0, D - 1)
            for dx in (-1, 0, 1):
                gx = ix0 + dx
                m = mzy & (gx >= 0) & (gx < D)
                w = wzy * kb1d(px - gx.float()) * m.float()
                gx_c = gx.clamp(0, D - 1)
                flat = (gz_c * D + gy_c) * D + gx_c
                acc_re = acc_re + w * v_re_flat[flat]
                acc_im = acc_im + w * v_im_flat[flat]
    return acc_re * ctf, acc_im * ctf

def make_inputs(B, D, S, seed, dev):
    g = torch.Generator(device="cpu").manual_seed(seed)
    vol_re = (torch.randn((D, D, D), generator=g) * 0.5).to(dev).contiguous()
    vol_im = (torch.randn((D, D, D), generator=g) * 0.5).to(dev).contiguous()
    A = torch.randn((B, 3, 3), generator=g)
    rot_mats, _ = torch.linalg.qr(A)
    rot_mats = rot_mats.to(dev).contiguous()
    ctf = (torch.randn((B, S, S), generator=g) * 0.5).to(dev).contiguous()
    return vol_re, vol_im, rot_mats, ctf

def roofline_us(B, D, S):
    pixels = B * S * S
    bytes_rw = (2.0 * D * D * D + B * 9.0 + 3.0 * pixels) * 4.0
    flops = pixels * 196.0
    return max(bytes_rw / HBM_PEAK_BPS, flops / VEC_FP32_PEAK_FLOPS) * 1e6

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
        ("cryoem_b64_d64_s64",     64,  64,  64),
        ("cryoem_b256_d64_s64",   256,  64,  64),
        ("cryoem_b128_d128_s128", 128, 128, 128),
    ]
    if args.profile:
        inp = make_inputs(64, 64, 64, 42, dev)
        for _ in range(4): cryoem_fourier_slice_insert(*inp, 4.0)
        torch.npu.synchronize()
        return

    sps, haps = [], []
    for idx, (name, B, D, S) in enumerate(cases):
        inp = make_inputs(B, D, S, 6026 + idx, dev)
        r_re, r_im = ref_eager(*inp, 4.0)
        s_re, s_im = cryoem_fourier_slice_insert(*inp, 4.0)
        torch.npu.synchronize()
        diff = max((s_re - r_re).abs().max().item(), (s_im - r_im).abs().max().item())
        ok = torch.allclose(s_re, r_re, atol=1e-4, rtol=1e-4) and torch.allclose(s_im, r_im, atol=1e-4, rtol=1e-4)
        t_op = bench_us(lambda: cryoem_fourier_slice_insert(*inp, 4.0))
        t_eg = bench_us(lambda: ref_eager(*inp, 4.0), warmup=2, iters=5)
        roof = roofline_us(B, D, S)
        sp = t_eg / t_op
        hap = min(100.0, roof / t_op * 100.0)
        sps.append(sp); haps.append(hap)
        print(f"[DEV] {name:24s} | ok={ok} diff={diff:.2e} | op={t_op:9.2f}us eager={t_eg:9.2f}us | {sp:6.2f}x | HAP={hap:5.1f}% (roof={roof:.1f}us)")
    print(f"[DEV] Geomean speedup={math.exp(sum(math.log(x) for x in sps)/len(sps)):.3f}x | Geomean HAP={math.exp(sum(math.log(max(x,1e-6)) for x in haps)/len(haps)):.1f}%")

if __name__ == "__main__":
    main()
