import argparse, math, sys, time, torch, torch_npu
from solution import gsplat_proj_2d_cov

HBM_PEAK_BPS = 1.6e12
VEC_PEAK_FLOPS = 19.6e12

def make_inputs(C, N, W, H, dev, seed=42):
    torch.manual_seed(seed)
    means = torch.randn(N, 3, dtype=torch.float32, device=dev) * 2.0
    means[:, 2] = torch.rand(N, dtype=torch.float32, device=dev) * 8.0 + 1.5
    if N >= 20:
        means[:N // 20, 2] = -1.0
    quats = torch.randn(N, 4, dtype=torch.float32, device=dev)
    scales = torch.rand(N, 3, dtype=torch.float32, device=dev) * 0.08 + 0.01
    viewmats = torch.eye(4, dtype=torch.float32, device=dev).unsqueeze(0).repeat(C, 1, 1)
    for c in range(C):
        ang = 0.1 * c
        ca, sa = math.cos(ang), math.sin(ang)
        viewmats[c, 0, 0] = ca; viewmats[c, 0, 2] = sa
        viewmats[c, 2, 0] = -sa; viewmats[c, 2, 2] = ca
        viewmats[c, 0, 3] = 0.2 * c
    Ks = torch.zeros(C, 3, 3, dtype=torch.float32, device=dev)
    Ks[:, 0, 0] = W * 0.8; Ks[:, 1, 1] = W * 0.8
    Ks[:, 0, 2] = W * 0.5; Ks[:, 1, 2] = H * 0.5; Ks[:, 2, 2] = 1.0
    return means, quats, scales, viewmats, Ks

def ref_eager(means, quats, scales, viewmats, Ks, W, H, eps2d=0.3, near_p=0.01, far_p=1e10, radius_clip=0.0):
    C, N = viewmats.size(0), means.size(0)
    if N == 0:
        dev = means.device
        return (
            torch.empty(C, 0, 2, dtype=torch.int32, device=dev),
            torch.empty(C, 0, 2, dtype=torch.float32, device=dev),
            torch.empty(C, 0, dtype=torch.float32, device=dev),
            torch.empty(C, 0, 3, dtype=torch.float32, device=dev),
            torch.empty(C, 0, dtype=torch.float32, device=dev),
        )
    R = viewmats[:, :3, :3]
    t = viewmats[:, :3, 3]
    mean_c = torch.einsum("cij,nj->cni", R, means) + t.unsqueeze(1)
    q = quats / quats.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    Rq = torch.stack([
        torch.stack([1-2*(y*y+z*z), 2*(x*y-w*z),   2*(x*z+w*y)], dim=-1),
        torch.stack([2*(x*y+w*z),   1-2*(x*x+z*z), 2*(y*z-w*x)], dim=-1),
        torch.stack([2*(x*z-w*y),   2*(y*z+w*x),   1-2*(x*x+y*y)], dim=-1),
    ], dim=-2)
    M = Rq * scales.unsqueeze(-2)
    cov3d = M @ M.transpose(-1, -2)
    cov_c = torch.einsum("cij,njk,clk->cnil", R, cov3d, R)
    fx = Ks[:, 0, 0].unsqueeze(1); fy = Ks[:, 1, 1].unsqueeze(1)
    cx = Ks[:, 0, 2].unsqueeze(1); cy = Ks[:, 1, 2].unsqueeze(1)
    xc, yc, zc = mean_c[..., 0], mean_c[..., 1], mean_c[..., 2]
    zc_safe = zc.clamp(min=1e-6)
    rz = 1.0 / zc_safe; rz2 = rz * rz
    tan_fx = 0.5 * W / fx; tan_fy = 0.5 * H / fy
    tx = zc_safe * (xc * rz).clamp(min=-(cx/fx + 0.3*tan_fx), max=((W-cx)/fx + 0.3*tan_fx))
    ty = zc_safe * (yc * rz).clamp(min=-(cy/fy + 0.3*tan_fy), max=((H-cy)/fy + 0.3*tan_fy))
    j00 = fx * rz; j02 = -fx * tx * rz2
    j11 = fy * rz; j12 = -fy * ty * rz2
    v00, v01, v02 = cov_c[..., 0, 0], cov_c[..., 0, 1], cov_c[..., 0, 2]
    v11, v12, v22 = cov_c[..., 1, 1], cov_c[..., 1, 2], cov_c[..., 2, 2]
    c00 = j00*(j00*v00 + j02*v02) + j02*(j00*v02 + j02*v22)
    c01 = j00*(j11*v01 + j12*v02) + j02*(j11*v12 + j12*v22)
    c11 = j11*(j11*v11 + j12*v12) + j12*(j11*v12 + j12*v22)
    det_orig = c00 * c11 - c01 * c01
    c00 = c00 + eps2d; c11 = c11 + eps2d
    det_blur = c00 * c11 - c01 * c01
    comp = torch.sqrt((det_orig / det_blur.clamp(min=1e-12)).clamp(min=0.005*0.005))
    inv_det = 1.0 / det_blur.clamp(min=1e-12)
    m2x = fx * xc * rz + cx; m2y = fy * yc * rz + cy
    rx = torch.ceil(3.33 * torch.sqrt(c00.clamp(min=0.0)))
    ry = torch.ceil(3.33 * torch.sqrt(c11.clamp(min=0.0)))
    valid = (zc >= near_p) & (zc <= far_p) & (det_blur > 0.0) & ~((rx <= radius_clip) & (ry <= radius_clip)) &             (m2x + rx > 0.0) & (m2x - rx < W) & (m2y + ry > 0.0) & (m2y - ry < H)
    vf = valid.float()
    radii = torch.stack([rx, ry], dim=-1).to(torch.int32) * valid.unsqueeze(-1).to(torch.int32)
    means2d = torch.stack([m2x, m2y], dim=-1) * vf.unsqueeze(-1)
    depths = zc * vf
    conics = torch.stack([c11*inv_det, -c01*inv_det, c00*inv_det], dim=-1) * vf.unsqueeze(-1)
    comps = comp * vf
    return radii, means2d, depths, conics, comps

def check_outputs(got, ref):
    names = ("radii", "means2d", "depths", "conics", "comps")
    if not isinstance(got, (tuple, list)) or len(got) != 5:
        got_len = len(got) if isinstance(got, (tuple, list)) else type(got).__name__
        return False, f"expected 5-tuple of tensors, got {got_len}"
    for i, nm in enumerate(names):
        g, r = got[i], ref[i]
        if not isinstance(g, torch.Tensor):
            return False, f"{nm}: expected Tensor, got {type(g).__name__}"
        if g.shape != r.shape:
            return False, f"{nm}: shape mismatch {tuple(g.shape)} != {tuple(r.shape)}"
        if g.dtype != r.dtype:
            return False, f"{nm}: dtype mismatch {g.dtype} != {r.dtype}"
        if g.device != r.device:
            return False, f"{nm}: device mismatch {g.device} != {r.device}"
    for i in (1, 2, 3, 4):
        if not torch.isfinite(got[i]).all().item():
            return False, f"{names[i]}: non-finite values detected"
    if ref[0].numel() == 0:
        return True, "ok"
    vr = (ref[0][..., 0] > 0) | (ref[0][..., 1] > 0)
    vg = (got[0][..., 0] > 0) | (got[0][..., 1] > 0)
    v = vr & vg
    culled = (~vr) & (~vg)
    cull_agree = (vr == vg).float().mean().item()
    r_exact = (got[0][v] == ref[0][v]).float().mean().item() if v.any() else 1.0
    r_max = (got[0][v] - ref[0][v]).abs().max().item() if v.any() else 0
    if cull_agree < 0.9995 or r_exact < 0.999 or r_max > 1:
        return False, f"cull_agree={cull_agree:.5f} radii_exact={r_exact:.4f} max={r_max}"
    if culled.any():
        if not (got[0][culled] == 0).all().item():
            return False, "radii: non-zero values on culled entries"
        for idx, nm in [(1, "m2d"), (2, "dep"), (3, "conic"), (4, "comp")]:
            if not (got[idx][culled] == 0.0).all().item():
                return False, f"{nm}: non-zero values on culled entries (max={got[idx][culled].abs().max().item():.3e})"
    if v.any():
        for idx, nm in [(1, "m2d"), (2, "dep"), (3, "conic"), (4, "comp")]:
            if not torch.allclose(got[idx][v], ref[idx][v], atol=1e-3, rtol=1e-3):
                return False, f"{nm} diff={(got[idx][v]-ref[idx][v]).abs().max().item():.3e}"
    return True, "ok"

def roofline_us(C, N):
    bytes_rw = (N * 10 + C * 25 + C * N * 9) * 4.0
    flops = C * N * 230.0
    return max(bytes_rw / HBM_PEAK_BPS, flops / VEC_PEAK_FLOPS) * 1e6

def bench_us(fn, warmup=8, iters=20):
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
        ("c1_n65536_720p",   1,  65536, 1280,  720),
        ("c1_n262144_1080p", 1, 262144, 1920, 1080),
        ("c4_n262144_1080p", 4, 262144, 1920, 1080),
    ]
    if args.profile:
        inp = make_inputs(1, 262144, 1920, 1080, dev)
        for _ in range(5): gsplat_proj_2d_cov(*inp, 1920, 1080)
        torch.npu.synchronize()
        return

    sps, haps, all_ok = [], [], True
    for name, C, N, W, H in cases:
        inp = make_inputs(C, N, W, H, dev)
        ref = ref_eager(*inp, W, H)
        got = gsplat_proj_2d_cov(*inp, W, H)
        torch.npu.synchronize()
        ok, msg = check_outputs(got, ref)
        all_ok = all_ok and ok
        r_exact = (got[0] == ref[0]).float().mean().item() if (isinstance(got, (tuple, list)) and len(got) == 5 and got[0].shape == ref[0].shape) else 0.0
        t_op = bench_us(lambda: gsplat_proj_2d_cov(*inp, W, H), warmup=6, iters=20)
        t_eg = bench_us(lambda: ref_eager(*inp, W, H), warmup=3, iters=10)
        roof = roofline_us(C, N)
        sp = t_eg / t_op
        hap = min(100.0, roof / t_op * 100.0)
        sps.append(sp); haps.append(hap)
        print(f"[DEV] {name:20s} | ok={ok} rex={r_exact:.4f} ({msg}) | op={t_op:8.2f}us eager={t_eg:8.2f}us | {sp:6.2f}x | HAP={hap:5.1f}% (roof={roof:.1f}us)")
    print(f"[DEV] Geomean speedup={math.exp(sum(math.log(x) for x in sps)/len(sps)):.3f}x | Geomean HAP={math.exp(sum(math.log(max(x,1e-6)) for x in haps)/len(haps)):.1f}%")
    if not all_ok:
        sys.exit(1)

if __name__ == "__main__":
    main()
