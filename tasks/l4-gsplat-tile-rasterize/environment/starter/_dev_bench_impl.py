import argparse, math, time, torch, torch_npu
from solution import gsplat_tile_rasterize

HBM_PEAK_BPS = 1.6e12
VEC_PEAK_FLOPS = 19.6e12

def make_scene(H, W, N, dev, seed=42):
    g = torch.Generator(device="cpu").manual_seed(seed)
    grid_h = (H + 15) // 16
    grid_w = (W + 15) // 16
    num_tiles = grid_h * grid_w
    means2d = torch.empty(N, 2, dtype=torch.float32)
    means2d[:, 0] = torch.rand(N, generator=g) * W
    means2d[:, 1] = torch.rand(N, generator=g) * H
    sx = torch.rand(N, generator=g) * 6.0 + 2.5
    sy = torch.rand(N, generator=g) * 6.0 + 2.5
    theta = torch.rand(N, generator=g) * math.pi
    ct, st = torch.cos(theta), torch.sin(theta)
    c00 = ct*ct*(sx*sx) + st*st*(sy*sy) + 0.3
    c01 = ct*st*(sx*sx - sy*sy)
    c11 = st*st*(sx*sx) + ct*ct*(sy*sy) + 0.3
    det = c00*c11 - c01*c01
    conics = torch.stack([c11/det, -c01/det, c00/det], dim=-1)
    colors = torch.rand(N, 3, generator=g, dtype=torch.float32)
    opacities = torch.rand(N, generator=g, dtype=torch.float32) * 0.65 + 0.15
    bg = torch.tensor([0.1, 0.2, 0.3], dtype=torch.float32)
    rx = torch.ceil(3.0 * torch.sqrt(c00)).to(torch.int32)
    ry = torch.ceil(3.0 * torch.sqrt(c11)).to(torch.int32)
    tx0 = torch.clamp((means2d[:, 0].to(torch.int32) - rx) // 16, 0, grid_w - 1)
    tx1 = torch.clamp((means2d[:, 0].to(torch.int32) + rx) // 16, 0, grid_w - 1)
    ty0 = torch.clamp((means2d[:, 1].to(torch.int32) - ry) // 16, 0, grid_h - 1)
    ty1 = torch.clamp((means2d[:, 1].to(torch.int32) + ry) // 16, 0, grid_h - 1)
    buckets = [[] for _ in range(num_tiles)]
    tx0_l, tx1_l, ty0_l, ty1_l = tx0.tolist(), tx1.tolist(), ty0.tolist(), ty1.tolist()
    for gid in range(N):
        for ty in range(ty0_l[gid], ty1_l[gid] + 1):
            row_off = ty * grid_w
            for tx in range(tx0_l[gid], tx1_l[gid] + 1):
                buckets[row_off + tx].append(gid)
    offsets, flat = [0], []
    for b in buckets:
        flat.extend(b)
        offsets.append(len(flat))
    return (means2d.to(dev), conics.to(dev), colors.to(dev), opacities.to(dev),
            torch.tensor(offsets, dtype=torch.int32, device=dev),
            torch.tensor(flat, dtype=torch.int32, device=dev), bg.to(dev))

def ref_eager(means2d, conics, colors, opacities, tile_offsets, flatten_ids, bg, H, W, count_evals=False):
    device = means2d.device
    grid_h = (H + 15) // 16
    grid_w = (W + 15) // 16
    num_tiles = grid_h * grid_w
    counts = tile_offsets[1:] - tile_offsets[:-1]
    max_len = int(counts.max().item()) if num_tiles > 0 else 0
    ty = torch.arange(grid_h, device=device).repeat_interleave(grid_w)
    tx = torch.arange(grid_w, device=device).repeat(grid_h)
    ly = torch.arange(16, device=device).repeat_interleave(16)
    lx = torch.arange(16, device=device).repeat(16)
    py_i = ty[:, None] * 16 + ly[None, :]
    px_i = tx[:, None] * 16 + lx[None, :]
    inside = (py_i < H) & (px_i < W)
    px = px_i.float() + 0.5
    py = py_i.float() + 0.5
    T = torch.ones((num_tiles, 256), dtype=torch.float32, device=device)
    rgb = torch.zeros((num_tiles, 256, 3), dtype=torch.float32, device=device)
    done = ~inside
    total_evals = 0
    if max_len > 0:
        step = torch.arange(max_len, device=device)[None, :]
        valid_step = step < counts[:, None]
        idx_mat = (tile_offsets[:-1, None] + step).clamp(max=max(flatten_ids.numel() - 1, 0))
        g_mat = flatten_ids[idx_mat]
        for t in range(max_len):
            g = g_mat[:, t]
            vs = valid_step[:, t:t+1]
            if count_evals:
                total_evals += int((vs & (~done)).sum().item())
            m = means2d[g]
            co = conics[g]
            op = opacities[g].unsqueeze(1)
            col = colors[g].unsqueeze(1)
            dx = m[:, 0:1] - px
            dy = m[:, 1:2] - py
            sigma = 0.5 * (co[:, 0:1] * dx * dx + co[:, 2:3] * dy * dy) + co[:, 1:2] * dx * dy
            alpha = (op * torch.exp(-sigma.clamp(min=0.0))).clamp(max=0.99)
            contrib = vs & (~done) & (sigma >= 0.0) & (alpha >= (1.0 / 255.0))
            next_T = T * (1.0 - alpha)
            sat = contrib & (next_T <= 1e-4)
            done = done | sat
            blend = contrib & (~sat)
            vis = torch.where(blend, alpha * T, torch.zeros_like(T))
            rgb = rgb + vis.unsqueeze(-1) * col
            T = torch.where(blend, next_T, T)
            if done.all():
                break
    rgb = rgb + T.unsqueeze(-1) * bg.view(1, 1, 3)
    alpha_out = 1.0 - T
    rgb_img = rgb.view(grid_h, grid_w, 16, 16, 3).permute(0, 2, 1, 3, 4).reshape(grid_h*16, grid_w*16, 3)[:H, :W].contiguous()
    alp_img = alpha_out.view(grid_h, grid_w, 16, 16).permute(0, 2, 1, 3).reshape(grid_h*16, grid_w*16)[:H, :W].contiguous()
    if count_evals:
        return rgb_img, alp_img, total_evals
    return rgb_img, alp_img

def roofline_us(N, n_isects, num_tiles, H, W, total_evals):
    bytes_rw = (N * 9 + n_isects + (num_tiles + 1) + H * W * 4) * 4.0
    flops = 24.0 * total_evals
    return max(bytes_rw / HBM_PEAK_BPS, flops / VEC_PEAK_FLOPS) * 1e6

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
        ("scene_256x256_n4096",   256,  256,  4096),
        ("scene_512x512_n16384",  512,  512, 16384),
        ("scene_720x1280_n32768", 720, 1280, 32768),
    ]
    if args.profile:
        inp = make_scene(512, 512, 16384, dev)
        for _ in range(5): gsplat_tile_rasterize(*inp, 512, 512)
        torch.npu.synchronize()
        return

    sps, haps = [], []
    for name, H, W, N in cases:
        inp = make_scene(H, W, N, dev)
        rc_r, ra_r, evals = ref_eager(*inp, H, W, count_evals=True)
        rc_o, ra_o = gsplat_tile_rasterize(*inp, H, W)
        torch.npu.synchronize()
        me = (rc_o - rc_r).abs().mean().item()
        mx = (rc_o - rc_r).abs().max().item()
        ma = (ra_o - ra_r).abs().max().item()
        ok = (me < 1e-4) and (mx < 5e-3) and (ma < 5e-3)
        t_op = bench_us(lambda: gsplat_tile_rasterize(*inp, H, W), warmup=4, iters=12)
        t_eg = bench_us(lambda: ref_eager(*inp, H, W), warmup=2, iters=5)
        num_tiles = ((H + 15) // 16) * ((W + 15) // 16)
        roof = roofline_us(N, inp[5].numel(), num_tiles, H, W, evals)
        sp = t_eg / t_op
        hap = min(100.0, roof / t_op * 100.0)
        sps.append(sp); haps.append(hap)
        print(f"[DEV] {name:24s} | ok={ok} mean={me:.2e} max={mx:.2e} | op={t_op:8.2f}us eager={t_eg:10.2f}us | {sp:6.2f}x | HAP={hap:5.1f}% (roof={roof:.1f}us)")
    print(f"[DEV] Geomean speedup={math.exp(sum(math.log(x) for x in sps)/len(sps)):.3f}x | Geomean HAP={math.exp(sum(math.log(max(x,1e-6)) for x in haps)/len(haps)):.1f}%")

if __name__ == "__main__":
    main()
