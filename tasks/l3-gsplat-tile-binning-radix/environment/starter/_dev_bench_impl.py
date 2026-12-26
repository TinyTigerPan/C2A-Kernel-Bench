import math, time
import torch, torch_npu
from solution import gsplat_tile_binning

HBM_PEAK_BPS = 1.6e12

def make_inputs(tile_w, tile_h, N, tile_size=16, max_rad=24, seed=42, dev=None):
    g = torch.Generator(device="cpu").manual_seed(seed)
    W, H = tile_w * tile_size, tile_h * tile_size
    means2d = torch.empty((N, 2), dtype=torch.float32)
    means2d[:, 0] = torch.rand(N, generator=g) * (W + 16) - 8.0
    means2d[:, 1] = torch.rand(N, generator=g) * (H + 16) - 8.0
    radii = torch.randint(-2, max_rad + 1, (N,), generator=g, dtype=torch.int32)
    depths = (torch.rand(N, generator=g) * 50.0 + 0.5).to(torch.float32)
    return means2d.to(dev).contiguous(), radii.to(dev).contiguous(), depths.to(dev).contiguous()

def ref_eager(means2d, radii, depths, tile_w, tile_h, tile_size=16):
    dev = means2d.device
    N = means2d.shape[0]
    num_tiles = tile_w * tile_h
    valid = radii > 0
    inv_ts = 1.0 / float(tile_size)
    tr = radii.float() * inv_ts
    tx = means2d[:, 0] * inv_ts
    ty = means2d[:, 1] * inv_ts
    tx_min = torch.floor(tx - tr).to(torch.int32).clamp(0, tile_w)
    ty_min = torch.floor(ty - tr).to(torch.int32).clamp(0, tile_h)
    tx_max = torch.ceil(tx + tr).to(torch.int32).clamp(0, tile_w)
    ty_max = torch.ceil(ty + tr).to(torch.int32).clamp(0, tile_h)
    dx = (tx_max - tx_min).clamp(min=0)
    dy = (ty_max - ty_min).clamp(min=0)
    tiles_per_gauss = torch.where(valid, dx * dy, torch.zeros_like(dx)).to(torch.int32)
    total = int(tiles_per_gauss.sum().item())
    if total == 0:
        return tiles_per_gauss, torch.zeros(num_tiles + 1, dtype=torch.int32, device=dev), torch.empty(0, dtype=torch.int32, device=dev)
    g_ids = torch.repeat_interleave(torch.arange(N, dtype=torch.int32, device=dev), tiles_per_gauss)
    cum = torch.cumsum(tiles_per_gauss, dim=0)
    starts = cum - tiles_per_gauss
    local_idx = torch.arange(total, dtype=torch.int32, device=dev) - torch.repeat_interleave(starts, tiles_per_gauss)
    dx_rep = dx[g_ids.long()]
    ly = torch.div(local_idx, dx_rep, rounding_mode="floor")
    lx = local_idx - ly * dx_rep
    tile_ids = (ty_min[g_ids.long()] + ly) * tile_w + (tx_min[g_ids.long()] + lx)
    d_bits = depths[g_ids.long()].view(torch.int32).to(torch.int64)
    keys = tile_ids.to(torch.int64) * 4294967296 + d_bits
    order = torch.argsort(keys, stable=True)
    sorted_g = g_ids[order].to(torch.int32).contiguous()
    counts = torch.bincount(tile_ids[order].long(), minlength=num_tiles).to(torch.int32)
    offsets = torch.zeros(num_tiles + 1, dtype=torch.int32, device=dev)
    offsets[1:] = torch.cumsum(counts, dim=0)
    return tiles_per_gauss, offsets, sorted_g

def roofline_us(N, num_tiles, M):
    bytes_rw = (N * 20 + (num_tiles + 1) * 4 + M * 28)
    return (bytes_rw / HBM_PEAK_BPS) * 1e6

def bench_us(fn, warmup=2, iters=6):
    for _ in range(warmup): fn()
    torch.npu.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters): fn()
    torch.npu.synchronize()
    return (time.perf_counter() - t0) / iters * 1e6

if __name__ == "__main__":
    dev = torch.device("npu:0")
    cases = [
        ("bin_256x256_n8192",   16, 16,  8192, 24),
        ("bin_512x512_n32768",  32, 32, 32768, 24),
        ("bin_720x1280_n65536", 80, 45, 65536, 24),
    ]
    for idx, (name, tw, th, N, mrad) in enumerate(cases):
        inp = make_inputs(tw, th, N, max_rad=mrad, seed=400 + idx, dev=dev)
        r_tpg, r_off, r_gid = ref_eager(*inp, tw, th, 16)
        o_tpg, o_off, o_gid = gsplat_tile_binning(*inp, tw, th, 16)
        torch.npu.synchronize()
        ok = torch.equal(r_tpg, o_tpg) and torch.equal(r_off, o_off) and torch.equal(r_gid, o_gid)
        t_op = bench_us(lambda: gsplat_tile_binning(*inp, tw, th, 16))
        t_eg = bench_us(lambda: ref_eager(*inp, tw, th, 16), warmup=1, iters=4)
        roof = roofline_us(N, tw * th, r_gid.numel())
        print(f"[DEV] {name:24s} | exact={ok} M={r_gid.numel():7d} | op={t_op:8.1f}us eager={t_eg:9.1f}us | {t_eg/t_op:6.2f}x | HAP={min(100.0, roof/t_op*100.0):5.2f}%")
