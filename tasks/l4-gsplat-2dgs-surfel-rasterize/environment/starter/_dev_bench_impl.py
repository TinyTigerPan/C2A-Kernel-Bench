import math, time, torch, torch_npu
from solution import gsplat_2dgs_surfel_rasterize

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
    tilt_u = (torch.rand(N, generator=g) - 0.5) * 0.04
    tilt_v = (torch.rand(N, generator=g) - 0.5) * 0.04
    M = torch.zeros(N, 3, 3, dtype=torch.float32)
    M[:, 0, 0] = sx * ct + means2d[:, 0] * tilt_u
    M[:, 0, 1] = -sy * st + means2d[:, 0] * tilt_v
    M[:, 0, 2] = means2d[:, 0]
    M[:, 1, 0] = sx * st + means2d[:, 1] * tilt_u
    M[:, 1, 1] = sy * ct + means2d[:, 1] * tilt_v
    M[:, 1, 2] = means2d[:, 1]
    M[:, 2, 0] = tilt_u
    M[:, 2, 1] = tilt_v
    M[:, 2, 2] = 1.0
    colors = torch.rand(N, 3, generator=g, dtype=torch.float32)
    nrm_raw = torch.randn(N, 3, generator=g, dtype=torch.float32)
    normals = nrm_raw / nrm_raw.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    opacities = torch.rand(N, generator=g, dtype=torch.float32) * 0.65 + 0.15
    bg = torch.tensor([0.1, 0.2, 0.3], dtype=torch.float32)
    rad = torch.ceil(3.0 * torch.maximum(sx, sy)).to(torch.int32)
    tx0 = torch.clamp((means2d[:, 0].to(torch.int32) - rad) // 16, 0, grid_w - 1)
    tx1 = torch.clamp((means2d[:, 0].to(torch.int32) + rad) // 16, 0, grid_w - 1)
    ty0 = torch.clamp((means2d[:, 1].to(torch.int32) - rad) // 16, 0, grid_h - 1)
    ty1 = torch.clamp((means2d[:, 1].to(torch.int32) + rad) // 16, 0, grid_h - 1)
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
    return (means2d.to(dev), M.to(dev), colors.to(dev), normals.to(dev), opacities.to(dev),
            torch.tensor(offsets, dtype=torch.int32, device=dev),
            torch.tensor(flat, dtype=torch.int32, device=dev), bg.to(dev))

def ref_eager(means2d, ray_transforms, colors, normals, opacities, tile_offsets, gauss_ids, bg, H, W):
    device = means2d.device
    grid_h, grid_w = (H + 15) // 16, (W + 15) // 16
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
    px, py = px_i.float() + 0.5, py_i.float() + 0.5
    T = torch.ones((num_tiles, 256), dtype=torch.float32, device=device)
    rgb = torch.zeros((num_tiles, 256, 3), dtype=torch.float32, device=device)
    nrm = torch.zeros((num_tiles, 256, 3), dtype=torch.float32, device=device)
    done = ~inside
    if max_len > 0 and gauss_ids.numel() > 0:
        steps = torch.arange(max_len, device=device)[None, :]
        valid_step = steps < counts[:, None]
        idx_mat = (tile_offsets[:-1, None] + steps).clamp(max=gauss_ids.numel() - 1)
        gid_mat = gauss_ids[idx_mat]
        for t in range(max_len):
            g = gid_mat[:, t]
            vs = valid_step[:, t:t+1]
            M = ray_transforms[g]
            hu = px.unsqueeze(-1) * M[:, 2:3, :] - M[:, 0:1, :]
            hv = py.unsqueeze(-1) * M[:, 2:3, :] - M[:, 1:2, :]
            rc = torch.cross(hu, hv, dim=-1)
            cz = rc[..., 2]
            ok_z = cz.abs() > 1e-6
            safe_cz = torch.where(ok_z, cz, torch.ones_like(cz))
            gw3 = (rc[..., 0] / safe_cz).square() + (rc[..., 1] / safe_cz).square()
            m = means2d[g]
            gw2 = 2.0 * ((m[:, 0:1] - px).square() + (m[:, 1:2] - py).square())
            sigma = 0.5 * torch.minimum(gw3, gw2)
            alpha = (opacities[g].unsqueeze(1) * torch.exp(-sigma.clamp(min=0.0))).clamp(max=0.999)
            contrib = vs & (~done) & ok_z & (alpha >= (1.0 / 255.0))
            next_T = T * (1.0 - alpha)
            sat = contrib & (next_T <= 1e-4)
            done = done | sat
            blend = contrib & (~sat)
            vis = torch.where(blend, alpha * T, torch.zeros_like(T))
            rgb = rgb + vis.unsqueeze(-1) * colors[g].unsqueeze(1)
            nrm = nrm + vis.unsqueeze(-1) * normals[g].unsqueeze(1)
            T = torch.where(blend, next_T, T)
            if done.all(): break
    rgb = rgb + T.unsqueeze(-1) * bg.view(1, 1, 3)
    alp = 1.0 - T
    rgb_img = rgb.view(grid_h, grid_w, 16, 16, 3).permute(0, 2, 1, 3, 4).reshape(grid_h*16, grid_w*16, 3)[:H, :W].contiguous()
    nrm_img = nrm.view(grid_h, grid_w, 16, 16, 3).permute(0, 2, 1, 3, 4).reshape(grid_h*16, grid_w*16, 3)[:H, :W].contiguous()
    alp_img = alp.view(grid_h, grid_w, 16, 16).permute(0, 2, 1, 3).reshape(grid_h*16, grid_w*16)[:H, :W].contiguous()
    return rgb_img, nrm_img, alp_img

def bench_us(fn, warmup=2, iters=6):
    for _ in range(warmup): fn()
    torch.npu.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters): fn()
    torch.npu.synchronize()
    return (time.perf_counter() - t0) / iters * 1e6

if __name__ == "__main__":
    dev = torch.device("npu:0")
    for name, H, W, N in [
        ("scene_256x256_n4096",   256,  256,  4096),
        ("scene_512x512_n16384",  512,  512, 16384),
        ("scene_720x1280_n32768", 720, 1280, 32768),
    ]:
        inp = make_scene(H, W, N, dev)
        rc_r, rn_r, ra_r = ref_eager(*inp, H, W)
        rc_o, rn_o, ra_o = gsplat_2dgs_surfel_rasterize(*inp, H, W)
        torch.npu.synchronize()
        ec = (rc_o - rc_r).abs().max().item()
        en = (rn_o - rn_r).abs().max().item()
        ea = (ra_o - ra_r).abs().max().item()
        t_op = bench_us(lambda: gsplat_2dgs_surfel_rasterize(*inp, H, W))
        t_eg = bench_us(lambda: ref_eager(*inp, H, W), warmup=1, iters=3)
        print(f"{name:24s} max=(c:{ec:.5f}, n:{en:.5f}, a:{ea:.5f}) op={t_op:.1f}us eager={t_eg:.1f}us sp={t_eg/t_op:.2f}x")
