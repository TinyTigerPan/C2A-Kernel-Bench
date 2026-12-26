import math, sys, time
import torch, torch_npu
import torch.nn.functional as F
sys.path.insert(0, "/workspace")
from solution import ccl_3d_voxel_union_find

HBM_PEAK_BPS = 1.6e12
VEC_OPS_PEAK = 9.2e12

def ref_eager(mask):
    B, D, H, W = mask.shape
    V = D * H * W
    fg = mask.ne(0)
    INF = V + 1
    idx = torch.arange(1, V + 1, device=mask.device, dtype=torch.int32).view(1, D, H, W).expand(B, D, H, W)
    p = torch.where(fg, idx, torch.full_like(idx, INF))
    p_flat = p.reshape(B, V)
    fg_flat = fg.reshape(B, V)
    zeros_i64 = torch.zeros((B, V), device=mask.device, dtype=torch.int64)
    inf_i32 = torch.full((B, V), INF, device=mask.device, dtype=torch.int32)
    for _ in range(128):
        nbr_min = (-F.max_pool3d(-p.float(), kernel_size=3, stride=1, padding=1)).to(torch.int32).reshape(B, V)
        new_p = torch.where(fg_flat, torch.minimum(p_flat, nbr_min), p_flat)
        valid_idx = torch.where(fg_flat, (p_flat - 1).to(torch.int64), zeros_i64)
        hook_val = torch.where(fg_flat, new_p, inf_i32)
        hooked = new_p.clone()
        hooked.scatter_reduce_(1, valid_idx, hook_val, reduce="amin", include_self=True)
        j_idx = torch.where(fg_flat, (hooked - 1).to(torch.int64), zeros_i64)
        next_p = torch.where(fg_flat, hooked.gather(1, j_idx), hooked)
        if torch.equal(next_p, p_flat):
            break
        p_flat = next_p
        p = p_flat.view(B, D, H, W)
    return torch.where(fg, p, torch.zeros_like(p)).contiguous()

def make_ct_mask(B, D, H, W, seed, dev):
    g = torch.Generator(device="cpu").manual_seed(seed)
    zz, yy, xx = torch.meshgrid(
        torch.linspace(0, 1, D), torch.linspace(0, 1, H), torch.linspace(0, 1, W), indexing="ij"
    )
    masks = []
    for b in range(B):
        m = torch.zeros((D, H, W), dtype=torch.bool)
        for _ in range(18):
            cz, cy, cx = torch.rand(3, generator=g).tolist()
            rz, ry, rx = (0.04 + 0.14 * torch.rand(3, generator=g)).tolist()
            m |= (((zz - cz) / rz) ** 2 + ((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2) <= 1.0
        m |= (torch.rand((D, H, W), generator=g) < 0.015)
        masks.append(m.to(torch.uint8))
    return torch.stack(masks, dim=0).to(dev).contiguous()

def roofline_us(B, D, H, W):
    voxels = B * D * H * W
    bytes_rw = voxels * (1 + 4 + 4 * 2)
    ops = voxels * 20.0
    return max(bytes_rw / HBM_PEAK_BPS, ops / VEC_OPS_PEAK) * 1e6

def bench_us(fn, warmup=2, iters=6):
    for _ in range(warmup): fn()
    torch.npu.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters): fn()
    torch.npu.synchronize()
    return (time.perf_counter() - t0) / iters * 1e6

def main():
    dev = torch.device("npu:0")
    cases = [
        ("ct_b4_16x32x32", 4, 16, 32, 32),
        ("ct_b4_32x64x64", 4, 32, 64, 64),
        ("ct_b8_32x64x64", 8, 32, 64, 64),
    ]
    sps, haps = [], []
    for idx, (name, B, D, H, W) in enumerate(cases):
        m = make_ct_mask(B, D, H, W, 2000 + idx, dev)
        ref = ref_eager(m)
        out = ccl_3d_voxel_union_find(m)
        torch.npu.synchronize()
        assert torch.equal(out, ref), f"Mismatch in {name}"
        t_op = bench_us(lambda: ccl_3d_voxel_union_find(m), warmup=3, iters=8)
        t_eg = bench_us(lambda: ref_eager(m), warmup=1, iters=3)
        roof = roofline_us(B, D, H, W)
        sp = t_eg / t_op
        hap = min(100.0, roof / t_op * 100.0)
        sps.append(sp); haps.append(hap)
        print(f"{name:18s} | op={t_op:8.2f} us | eager={t_eg:10.2f} us | sp={sp:6.2f}x | roof={roof:6.2f} us | HAP={hap:5.2f}%")
    print(f"Geomean speedup={math.exp(sum(math.log(x) for x in sps)/len(sps)):.2f}x | Geomean HAP={math.exp(sum(math.log(max(x,1e-6)) for x in haps)/len(haps)):.2f}%")

if __name__ == "__main__":
    main()
