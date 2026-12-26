import argparse, math, time
import torch, torch_npu
from solution import nerfacc_octree_raymarch

HBM_PEAK_BPS = 1.6e12

def make_nerfacc_inputs(R, G, step_size, max_steps, seed, dev):
    torch.manual_seed(seed)
    theta = torch.rand(R, device=dev) * (2.0 * math.pi)
    phi = torch.acos((2.0 * torch.rand(R, device=dev) - 1.0).clamp(-1.0, 1.0))
    rad = 1.6 + 0.4 * torch.rand(R, device=dev)
    ox = rad * torch.sin(phi) * torch.cos(theta)
    oy = rad * torch.sin(phi) * torch.sin(theta)
    oz = rad * torch.cos(phi)
    rays_o = torch.stack([ox, oy, oz], dim=-1).contiguous()
    target = (torch.rand(R, 3, device=dev) - 0.5) * 1.4
    d = target - rays_o
    rays_d = (d / d.norm(dim=-1, keepdim=True).clamp(min=1e-6)).contiguous()
    t_min = torch.full((R,), 0.1, dtype=torch.float32, device=dev)
    t_max = torch.full((R,), 4.0, dtype=torch.float32, device=dev)
    aabb = torch.tensor([-1.0, -1.0, -1.0, 1.0, 1.0, 1.0], dtype=torch.float32, device=dev)

    coords = torch.linspace(-1.0 + 1.0 / G, 1.0 - 1.0 / G, G, device=dev)
    gx, gy, gz = torch.meshgrid(coords, coords, coords, indexing="ij")
    r2 = gx * gx + gy * gy + gz * gz
    occ_bool = ((r2 >= 0.25) & (r2 <= 0.42)) | (((gx - 0.35) ** 2 + (gy + 0.25) ** 2 + gz ** 2) <= 0.06)
    occ_flat = occ_bool.reshape(-1).to(torch.int32)
    occ_bytes = occ_flat.view(-1, 8)
    shifts = torch.arange(8, device=dev, dtype=torch.int32)
    occ_bitfield = (occ_bytes << shifts).sum(dim=1).to(torch.uint8).contiguous()
    return rays_o, rays_d, t_min, t_max, occ_bitfield, aabb

def ref_nerfacc(rays_o, rays_d, t_min, t_max, occ_bitfield, aabb, step_size, max_steps):
    R = rays_o.size(0)
    dev = rays_o.device
    G = round((occ_bitfield.numel() * 8) ** (1.0 / 3.0))
    t_starts = torch.zeros((R, max_steps), dtype=torch.float32, device=dev)
    t_ends = torch.zeros((R, max_steps), dtype=torch.float32, device=dev)
    n_samples = torch.zeros((R,), dtype=torch.int32, device=dev)
    if R == 0 or max_steps <= 0:
        return t_starts, t_ends, n_samples

    inv_d = torch.where(rays_d.abs() > 1e-8, 1.0 / rays_d, torch.where(rays_d >= 0, 1e8, -1e8))
    t0_s = (aabb[:3].unsqueeze(0) - rays_o) * inv_d
    t1_s = (aabb[3:].unsqueeze(0) - rays_o) * inv_d
    t_enter = torch.maximum(t_min, torch.minimum(t0_s, t1_s).max(dim=-1).values)
    t_exit = torch.minimum(t_max, torch.maximum(t0_s, t1_s).min(dim=-1).values)
    max_span = (t_exit - t_enter).clamp(min=0.0).max().item()
    if max_span <= 0.0:
        return t_starts, t_ends, n_samples

    K_dense = int(math.ceil(max_span / step_size))
    inv_v = float(G) / (aabb[3:] - aabb[:3])
    chunk = 4096
    k_idx = torch.arange(K_dense, device=dev, dtype=torch.float32)
    for r0 in range(0, R, chunk):
        r1 = min(R, r0 + chunk)
        te = t_enter[r0:r1].unsqueeze(1)
        tx = t_exit[r0:r1].unsqueeze(1)
        s0 = te + k_idx.unsqueeze(0) * step_size
        valid = s0 < tx
        s1 = torch.minimum(s0 + step_size, tx)
        tm = 0.5 * (s0 + s1)
        pm = rays_o[r0:r1].unsqueeze(1) + tm.unsqueeze(-1) * rays_d[r0:r1].unsqueeze(1)
        ijk = torch.floor((pm - aabb[:3]) * inv_v).to(torch.int64).clamp(0, G - 1)
        vid = (ijk[..., 0] * G + ijk[..., 1]) * G + ijk[..., 2]
        occ = (((occ_bitfield[vid >> 3].to(torch.int32) >> (vid & 7).to(torch.int32)) & 1) != 0) & valid
        pos = occ.to(torch.int32).cumsum(dim=1) - 1
        keep = occ & (pos < max_steps)
        rr, kk = keep.nonzero(as_tuple=True)
        cc = pos[rr, kk].to(torch.int64)
        t_starts[r0:r1][rr, cc] = s0[rr, kk]
        t_ends[r0:r1][rr, cc] = s1[rr, kk]
        n_samples[r0:r1] = occ.sum(dim=1).clamp(max=max_steps).to(torch.int32)
    return t_starts, t_ends, n_samples

def check_nerfacc(got, ref, max_steps):
    ts_g, te_g, ns_g = got
    ts_r, te_r, ns_r = ref
    if ts_g.shape != ts_r.shape or te_g.shape != te_r.shape or ns_g.shape != ns_r.shape:
        return False, f"shape mismatch {ts_g.shape} vs {ts_r.shape}"
    if ts_g.dtype != torch.float32 or te_g.dtype != torch.float32 or ns_g.dtype != torch.int32:
        return False, f"dtype mismatch ts={ts_g.dtype} te={te_g.dtype} ns={ns_g.dtype}"
    if ts_g.device != ts_r.device or te_g.device != te_r.device or ns_g.device != ns_r.device:
        return False, f"device mismatch {ts_g.device} vs {ts_r.device}"
    if not (torch.isfinite(ts_g).all().item() and torch.isfinite(te_g).all().item()):
        return False, "non-finite values in t_starts or t_ends"
    if ns_g.numel() > 0:
        if (ns_g < 0).any().item() or (ns_g > max_steps).any().item():
            return False, f"n_samples out of [0, {max_steps}]"
    # Trailing slots must be exactly 0.0
    if max_steps > 0 and ns_g.numel() > 0:
        col = torch.arange(max_steps, device=ts_g.device).unsqueeze(0)
        trail = col >= ns_g.unsqueeze(1)
        if trail.any():
            if not ((ts_g[trail] == 0.0).all().item() and (te_g[trail] == 0.0).all().item()):
                return False, "non-zero trailing slots"
    exact_mask = (ns_g == ns_r)
    exact_frac = exact_mask.float().mean().item() if ns_g.numel() > 0 else 1.0
    max_n_diff = (ns_g - ns_r).abs().max().item() if ns_g.numel() > 0 else 0
    if exact_frac < 0.995 or max_n_diff > 1:
        return False, f"n_samples mismatch exact={exact_frac:.4f} max_diff={max_n_diff}"
    if exact_mask.any() and ts_g.size(1) > 0:
        d_s = (ts_g[exact_mask] - ts_r[exact_mask]).abs().max().item()
        d_e = (te_g[exact_mask] - te_r[exact_mask]).abs().max().item()
        if d_s > 1e-4 or d_e > 1e-4:
            return False, f"interval diff ts={d_s:.2e} te={d_e:.2e}"
    return True, f"exact={exact_frac*100:.2f}%"

def roofline_us(R, G, max_steps):
    bytes_rw = R * (8 * 4 + 2 * max_steps * 4 + 4) + (G ** 3) // 8 + 24
    return (bytes_rw / HBM_PEAK_BPS) * 1e6

def bench_us(fn, warmup=3, iters=10):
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
        ("rays4096_g64_s128",  4096,  64, 0.008, 128),
        ("rays16384_g64_s256", 16384, 64, 0.008, 256),
        ("rays32768_g64_s256", 32768, 64, 0.008, 256),
    ]
    if args.profile:
        R, G, ss, ms = 16384, 64, 0.008, 256
        inp = make_nerfacc_inputs(R, G, ss, ms, 42 + R + G, dev)
        for _ in range(3):
            nerfacc_octree_raymarch(*inp, ss, ms)
        torch.npu.synchronize()
        return
    sps, haps = [], []
    for name, R, G, ss, ms in cases:
        inp = make_nerfacc_inputs(R, G, ss, ms, 42 + R + G, dev)
        ref = ref_nerfacc(*inp, ss, ms)
        got = nerfacc_octree_raymarch(*inp, ss, ms)
        torch.npu.synchronize()
        ok, info = check_nerfacc(got, ref, ms)
        t_op = bench_us(lambda: nerfacc_octree_raymarch(*inp, ss, ms), warmup=3, iters=10)
        t_eg = bench_us(lambda: ref_nerfacc(*inp, ss, ms), warmup=2, iters=8)
        roof = roofline_us(R, G, ms)
        sp = t_eg / t_op
        hap = min(100.0, roof / t_op * 100.0)
        sps.append(sp); haps.append(hap)
        print(f"[DEV] {name:24s} | ok={ok} ({info}) | op={t_op:8.1f}us eager={t_eg:9.1f}us | {sp:6.2f}x | HAP={hap:5.2f}% (roof={roof:.1f}us)")
    print(f"[DEV] Geomean speedup={math.exp(sum(math.log(x) for x in sps)/len(sps)):.3f}x | Geomean HAP={math.exp(sum(math.log(max(x,1e-6)) for x in haps)/len(haps)):.2f}%")

if __name__ == "__main__":
    main()
