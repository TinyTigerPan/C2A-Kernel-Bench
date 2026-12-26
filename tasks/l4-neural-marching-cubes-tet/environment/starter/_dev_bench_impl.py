import argparse, math, time
import torch, torch_npu
from solution import marching_tetrahedra_extract

HBM_PEAK_BPS = 1.6e12
VEC_FP32_PEAK_FLOPS = 9.2e12

MT_NUM_TRIS = torch.tensor([0, 1, 1, 2, 1, 2, 2, 1, 1, 2, 2, 1, 2, 1, 1, 0], dtype=torch.int32)
MT_TRI_TABLE = torch.tensor([
    [-1, -1, -1, -1, -1, -1], [ 1,  0,  2, -1, -1, -1],
    [ 4,  0,  3, -1, -1, -1], [ 1,  4,  2,  1,  3,  4],
    [ 3,  1,  5, -1, -1, -1], [ 2,  3,  0,  2,  5,  3],
    [ 1,  4,  0,  1,  5,  4], [ 4,  2,  5, -1, -1, -1],
    [ 4,  5,  2, -1, -1, -1], [ 4,  1,  0,  4,  5,  1],
    [ 3,  2,  0,  3,  5,  2], [ 1,  3,  5, -1, -1, -1],
    [ 4,  1,  2,  4,  3,  1], [ 3,  0,  4, -1, -1, -1],
    [ 2,  0,  1, -1, -1, -1], [-1, -1, -1, -1, -1, -1],
], dtype=torch.long)
MT_EDGE_V0 = torch.tensor([0, 0, 0, 1, 1, 2], dtype=torch.long)
MT_EDGE_V1 = torch.tensor([1, 2, 3, 2, 3, 3], dtype=torch.long)

def make_tet_grid(G, seed, dev):
    g = torch.Generator(device="cpu").manual_seed(seed)
    n1 = G + 1
    lin = torch.linspace(-1.0, 1.0, n1, dtype=torch.float32)
    gx, gy, gz = torch.meshgrid(lin, lin, lin, indexing="ij")
    verts = torch.stack([gx, gy, gz], dim=-1).reshape(-1, 3) + 0.01 * torch.randn((n1**3, 3), generator=g)
    r = torch.sqrt((verts * verts).sum(dim=-1))
    sdf = (r - 0.65) + 0.18 * torch.sin(4.0 * verts[:, 0]) * torch.cos(4.0 * verts[:, 1]) * torch.sin(4.0 * verts[:, 2])
    sdf = torch.where(sdf.abs() < 1e-4, torch.full_like(sdf, 1e-3), sdf)
    ix = torch.arange(G, dtype=torch.int32)
    cx, cy, cz = torch.meshgrid(ix, ix, ix, indexing="ij")
    cx, cy, cz = cx.reshape(-1), cy.reshape(-1), cz.reshape(-1)
    def vid(dx, dy, dz): return (cx + dx) * (n1 * n1) + (cy + dy) * n1 + (cz + dz)
    v000, v100, v010, v110 = vid(0,0,0), vid(1,0,0), vid(0,1,0), vid(1,1,0)
    v001, v101, v011, v111 = vid(0,0,1), vid(1,0,1), vid(0,1,1), vid(1,1,1)
    tets = torch.cat([
        torch.stack([v000, v100, v110, v111], dim=-1),
        torch.stack([v000, v100, v111, v101], dim=-1),
        torch.stack([v000, v101, v111, v001], dim=-1),
        torch.stack([v000, v010, v111, v110], dim=-1),
        torch.stack([v000, v010, v011, v111], dim=-1),
        torch.stack([v000, v001, v111, v011], dim=-1),
    ], dim=0).contiguous()
    return verts.to(dev).contiguous(), sdf.to(dev).contiguous(), tets.to(dev).contiguous()

def ref_eager(verts, sdf, tets):
    T = tets.shape[0]
    if T == 0:
        return torch.empty((0, 2, 3, 3), dtype=torch.float32, device=verts.device), torch.empty((0,), dtype=torch.int32, device=verts.device)
    tl = tets.long()
    s = sdf[tl]
    p = verts[tl]
    occ = (s > 0).long()
    code = occ[:, 0] | (occ[:, 1] << 1) | (occ[:, 2] << 2) | (occ[:, 3] << 3)
    num_t = MT_NUM_TRIS.to(verts.device)[code]
    tri_tab = MT_TRI_TABLE.to(verts.device)[code]
    valid = tri_tab >= 0
    eidx = tri_tab.clamp(min=0)
    e0 = MT_EDGE_V0.to(verts.device)[eidx]
    e1 = MT_EDGE_V1.to(verts.device)[eidx]
    row = torch.arange(T, device=verts.device).unsqueeze(1)
    sa = s[row, e0].abs().unsqueeze(-1)
    sb = s[row, e1].abs().unsqueeze(-1)
    interp = (sb * p[row, e0] + sa * p[row, e1]) / (sa + sb).clamp(min=1e-12)
    interp = torch.where(valid.unsqueeze(-1), interp, torch.zeros_like(interp))
    return interp.view(T, 2, 3, 3), num_t

def roofline_us(V, T):
    bytes_rw = (V * 4.0 + T * 23.0) * 4.0
    flops = T * 64.0
    return max(bytes_rw / HBM_PEAK_BPS, flops / VEC_FP32_PEAK_FLOPS) * 1e6

def bench_us(fn, warmup=4, iters=15):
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
        ("dmtet_grid22_64k",  22),
        ("dmtet_grid28_131k", 28),
        ("dmtet_grid36_280k", 36),
    ]
    if args.profile:
        inp = make_tet_grid(28, 42, dev)
        for _ in range(5): marching_tetrahedra_extract(*inp)
        torch.npu.synchronize()
        return
    sps, haps = [], []
    for idx, (name, G) in enumerate(cases):
        inp = make_tet_grid(G, 42 + idx, dev)
        tv_r, tc_r = ref_eager(*inp)
        tv_o, tc_o = marching_tetrahedra_extract(*inp)
        torch.npu.synchronize()
        err = (tv_o - tv_r).abs().max().item()
        ok = torch.equal(tc_o, tc_r) and torch.allclose(tv_o, tv_r, atol=1e-4, rtol=1e-4)
        t_op = bench_us(lambda: marching_tetrahedra_extract(*inp))
        t_eg = bench_us(lambda: ref_eager(*inp), warmup=3, iters=10)
        roof = roofline_us(inp[0].shape[0], inp[2].shape[0])
        sp = t_eg / t_op
        hap = min(100.0, roof / t_op * 100.0)
        sps.append(sp); haps.append(hap)
        print(f"[DEV] {name:24s} | ok={ok} err={err:.2e} | op={t_op:8.2f}us eager={t_eg:9.2f}us | {sp:6.2f}x | HAP={hap:5.1f}% (roof={roof:.1f}us)")
    print(f"[DEV] Geomean speedup={math.exp(sum(math.log(x) for x in sps)/len(sps)):.3f}x | Geomean HAP={math.exp(sum(math.log(max(x,1e-6)) for x in haps)/len(haps)):.1f}%")

if __name__ == "__main__":
    main()
