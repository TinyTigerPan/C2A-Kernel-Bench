import argparse, math, time
import torch, torch_npu
from solution import nvdiffrast_antialias_silhouette

HBM_PEAK_BPS = 1.6e12

def make_nvdiffrast_inputs(B, H, W, C, T, seed, dev):
    torch.manual_seed(seed)
    n_side = int(math.ceil(math.sqrt(T / 2.0)))
    gy, gx = torch.meshgrid(
        torch.linspace(-0.88, 0.88, n_side + 1),
        torch.linspace(-0.88, 0.88, n_side + 1),
        indexing="ij",
    )
    jitter = (torch.rand(n_side + 1, n_side + 1, 2) - 0.5) * (0.6 / n_side)
    vx = (gx + jitter[..., 0]).reshape(-1)
    vy = (gy + jitter[..., 1]).reshape(-1)
    V = vx.numel()
    vw = 0.8 + 0.6 * torch.rand(V)
    vz = (0.1 + 0.8 * torch.rand(V)) * vw
    pos_clip_cpu = torch.stack([vx * vw, vy * vw, vz, vw], dim=-1).contiguous()

    iy = torch.arange(n_side)
    ix = torch.arange(n_side)
    yy, xx = torch.meshgrid(iy, ix, indexing="ij")
    v00 = (yy * (n_side + 1) + xx).reshape(-1)
    t1 = torch.stack([v00, v00 + 1, v00 + n_side + 2], dim=-1)
    t2 = torch.stack([v00, v00 + n_side + 2, v00 + n_side + 1], dim=-1)
    tri_cpu = torch.cat([t1, t2], dim=0)[:T].to(torch.int32).contiguous()

    xh, yh = 0.5 * W, 0.5 * H
    px_ndc = (torch.arange(W, dtype=torch.float32) + 0.5 - xh) / xh
    py_ndc = (torch.arange(H, dtype=torch.float32) + 0.5 - yh) / yh
    Pyy, Pxx = torch.meshgrid(py_ndc, px_ndc, indexing="ij")

    ndc = pos_clip_cpu[:, :3] / pos_clip_cpu[:, 3:4]
    tv = ndc[tri_cpu.long()]
    keep_ids = (torch.rand(T) < 0.60).nonzero(as_tuple=True)[0].tolist()

    zbuf = torch.full((H, W), 1e9, dtype=torch.float32)
    tid_map = torch.zeros((H, W), dtype=torch.int32)
    tv_x = (tv[:, :, 0] + 1.0) * xh
    tv_y = (tv[:, :, 1] + 1.0) * yh
    xmin_t = tv_x.min(dim=1).values.floor().long().clamp(0, W - 1).tolist()
    xmax_t = tv_x.max(dim=1).values.ceil().long().clamp(0, W - 1).tolist()
    ymin_t = tv_y.min(dim=1).values.floor().long().clamp(0, H - 1).tolist()
    ymax_t = tv_y.max(dim=1).values.ceil().long().clamp(0, H - 1).tolist()
    for t in keep_ids:
        x0, x1 = xmin_t[t], xmax_t[t]
        y0, y1 = ymin_t[t], ymax_t[t]
        if x1 < x0 or y1 < y0:
            continue
        ax, ay, az = tv[t, 0].tolist()
        bx, by, bz = tv[t, 1].tolist()
        cx, cy, cz = tv[t, 2].tolist()
        sub_x = Pxx[y0:y1+1, x0:x1+1]
        sub_y = Pyy[y0:y1+1, x0:x1+1]
        e0 = (bx - ax) * (sub_y - ay) - (by - ay) * (sub_x - ax)
        e1 = (cx - bx) * (sub_y - by) - (cy - by) * (sub_x - bx)
        e2 = (ax - cx) * (sub_y - cy) - (ay - cy) * (sub_x - cx)
        inside = ((e0 >= 0) & (e1 >= 0) & (e2 >= 0)) | ((e0 <= 0) & (e1 <= 0) & (e2 <= 0))
        z_t = (az + bz + cz) / 3.0
        better = inside & (z_t < zbuf[y0:y1+1, x0:x1+1])
        zbuf[y0:y1+1, x0:x1+1] = torch.where(better, torch.tensor(z_t), zbuf[y0:y1+1, x0:x1+1])
        tid_map[y0:y1+1, x0:x1+1] = torch.where(better, torch.tensor(t + 1, dtype=torch.int32), tid_map[y0:y1+1, x0:x1+1])

    rast = tid_map.unsqueeze(0).expand(B, H, W).contiguous().to(dev)
    tri_colors = torch.rand((T + 1, C), dtype=torch.float32)
    tri_colors[0] = 0.05
    color = tri_colors[tid_map.long()].unsqueeze(0).expand(B, H, W, C).contiguous().to(dev)
    return color, rast, pos_clip_cpu.to(dev), tri_cpu.to(dev)

def ref_nvdiffrast(color, rast_tri_id, pos_clip, tri_idx):
    B, H, W, C = color.shape
    dev = color.device
    out = color.clone().reshape(B * H * W, C)
    color_flat = color.reshape(B * H * W, C)
    xh = 0.5 * W
    yh = 0.5 * H
    ndc_z = pos_clip[:, 2] / pos_clip[:, 3]
    tri_z = ndc_z[tri_idx.long()].mean(dim=1)

    def process_dir(d):
        if d == 0:
            if W <= 1: return
            id0 = rast_tri_id[:, :, :-1]
            id1 = rast_tri_id[:, :, 1:]
        else:
            if H <= 1: return
            id0 = rast_tri_id[:, :-1, :]
            id1 = rast_tri_id[:, 1:, :]
        diff = (id0 != id1) & ((id0 > 0) | (id1 > 0))
        bb, yy, xx = diff.nonzero(as_tuple=True)
        if bb.numel() == 0:
            return
        i0 = id0[bb, yy, xx]
        i1 = id1[bb, yy, xx]
        z0 = torch.where(i0 > 0, tri_z[(i0 - 1).clamp(min=0).long()], torch.tensor(1e30, device=dev))
        z1 = torch.where(i1 > 0, tri_z[(i1 - 1).clamp(min=0).long()], torch.tensor(1e30, device=dev))
        use0 = (i0 > 0) & ((i1 <= 0) | (z0 <= z1))
        tri = torch.where(use0, i0 - 1, i1 - 1).long()
        ds = torch.where(use0, torch.tensor(1.0, device=dev), torch.tensor(-1.0, device=dev))
        px = torch.where(use0, xx, xx + (1 - d)).float()
        py = torch.where(use0, yy, yy + d).float()

        verts = tri_idx[tri].long()
        p = pos_clip[verts]
        inv_w = 1.0 / p[..., 3]
        fx = px + 0.5 - xh
        fy = py + 0.5 - yh
        vx = p[..., 0] * inv_w * xh - fx.unsqueeze(1)
        vy = p[..., 1] * inv_w * yh - fy.unsqueeze(1)
        if d == 1:
            vx, vy = vy, vx

        ea = torch.tensor([1, 2, 0], device=dev)
        eb = torch.tensor([2, 0, 1], device=dev)
        xa, ya = vx[:, ea], vy[:, ea]
        xb, yb = vx[:, eb], vy[:, eb]
        dx = xb - xa
        dy = yb - ya
        valid_e = (ya * yb <= 0.0) & (dy.abs() > 1e-12)
        safe_dy = torch.where(valid_e, dy, torch.ones_like(dy))
        de = ds.unsqueeze(1) * (xa * dy - ya * dx) / safe_dy
        de = torch.where(valid_e, de, torch.full_like(de, -1e30))

        best_d, best_idx = de.max(dim=1)
        row_ar = torch.arange(bb.numel(), device=dev)
        best_dx = dx[row_ar, best_idx]
        best_dy = dy[row_ar, best_idx]
        has_valid = valid_e.any(dim=1)
        ok = has_valid & (best_dy.abs() >= best_dx.abs()) & (best_d > -0.0625) & (best_d < 1.0625)
        if not ok.any():
            return
        bb, yy, xx = bb[ok], yy[ok], xx[ok]
        ds = ds[ok]
        dc = best_d[ok].clamp(0.0, 1.0)
        alpha = ds * (0.5 - dc)

        p0_idx = (bb * H + yy) * W + xx
        p1_idx = p0_idx + (W if d == 1 else 1)
        delta = alpha.unsqueeze(1) * (color_flat[p1_idx] - color_flat[p0_idx])
        dst_idx = torch.where(alpha > 0.0, p0_idx, p1_idx)
        out.index_add_(0, dst_idx, delta)

    process_dir(0)
    process_dir(1)
    return out.reshape(B, H, W, C)

def roofline_us(B, H, W, C, V, T):
    bytes_rw = (B * H * W * (2 * C + 1) + V * 4 + T * 3) * 4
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
        ("mesh_b1_256x256_c3_t2048",  1, 256,  256,  3, 2048),
        ("mesh_b2_512x512_c4_t4096",  2, 512,  512,  4, 4096),
        ("mesh_b1_720x1280_c3_t8192", 1, 720,  1280, 3, 8192),
    ]
    if args.profile:
        inp = make_nvdiffrast_inputs(2, 512, 512, 4, 4096, 614, dev)
        for _ in range(3):
            nvdiffrast_antialias_silhouette(*inp)
        torch.npu.synchronize()
        return
    sps, haps = [], []
    for name, B, H, W, C, T in cases:
        inp = make_nvdiffrast_inputs(B, H, W, C, T, 100 + H + B, dev)
        ref = ref_nvdiffrast(*inp)
        got = nvdiffrast_antialias_silhouette(*inp)
        torch.npu.synchronize()
        max_err = (got - ref).abs().max().item()
        ok = max_err < 1e-3
        t_op = bench_us(lambda: nvdiffrast_antialias_silhouette(*inp), warmup=3, iters=10)
        t_eg = bench_us(lambda: ref_nvdiffrast(*inp), warmup=2, iters=8)
        roof = roofline_us(B, H, W, C, inp[2].size(0), T)
        sp = t_eg / t_op
        hap = min(100.0, roof / t_op * 100.0)
        sps.append(sp); haps.append(hap)
        print(f"[DEV] {name:28s} | ok={ok} (err={max_err:.2e}) | op={t_op:8.1f}us eager={t_eg:9.1f}us | {sp:6.2f}x | HAP={hap:5.2f}% (roof={roof:.1f}us)")
    print(f"[DEV] Geomean speedup={math.exp(sum(math.log(x) for x in sps)/len(sps)):.3f}x | Geomean HAP={math.exp(sum(math.log(max(x,1e-6)) for x in haps)/len(haps)):.2f}%")

if __name__ == "__main__":
    main()
