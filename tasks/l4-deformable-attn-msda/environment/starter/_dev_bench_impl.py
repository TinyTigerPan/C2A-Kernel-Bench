import argparse, math, time, torch, torch_npu
import torch.nn.functional as F
from solution import deformable_attn_msda

HBM_PEAK_BPS = 1.6e12
VEC_PEAK_FLOPS = 19.6e12

def ref_eager(value, spatial_shapes, level_start_index, sampling_locations, attention_weights):
    B, S, M, C = value.shape
    _, Q, _, L, P, _ = sampling_locations.shape
    shapes = spatial_shapes.tolist()
    value_list = value.split([h * w for h, w in shapes], dim=1)
    sampling_grids = 2.0 * sampling_locations - 1.0
    out = torch.zeros((B * M, C, Q), dtype=value.dtype, device=value.device)
    for lid, (H_, W_) in enumerate(shapes):
        val_l = value_list[lid].flatten(2).transpose(1, 2).reshape(B * M, C, H_, W_)
        grid_l = sampling_grids[:, :, :, lid].transpose(1, 2).flatten(0, 1)
        samp_l = F.grid_sample(val_l, grid_l, mode="bilinear", padding_mode="zeros", align_corners=False)
        w_l = attention_weights[:, :, :, lid].transpose(1, 2).flatten(0, 1).unsqueeze(1)
        out = out + (samp_l * w_l).sum(dim=-1)
    return out.view(B, M, C, Q).permute(0, 3, 1, 2).contiguous()

def roofline_us(B, S, Q, M, L, P, C):
    val_elems = min(B * S * M * C, B * Q * M * L * P * 4 * C)
    bytes_rw = (val_elems + B * Q * M * L * P * 3 + B * Q * M * C) * 4.0
    flops = B * Q * M * L * P * (8.0 * C + 12.0)
    return max(bytes_rw / HBM_PEAK_BPS, flops / VEC_PEAK_FLOPS) * 1e6

def bench_us(fn, warmup=6, iters=20):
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
        ("detr_b2_q900_c32",       2, [(100,100),(50,50),(25,25),(13,13)],   900, 8, 4, 32),
        ("detr_enc_b1_q13294_c32", 1, [(100,100),(50,50),(25,25),(13,13)], 13294, 8, 4, 32),
        ("dino_b2_q10240_c64",     2, [(80,100),(40,50),(20,25),(10,13)],  10240, 8, 4, 64),
    ]
    if args.profile:
        B, shapes, Q, M, P, C = 1, [(100,100),(50,50),(25,25),(13,13)], 13294, 8, 4, 32
        L, S = len(shapes), sum(h*w for h,w in shapes)
        ss = torch.tensor(shapes, dtype=torch.int64, device=dev)
        ls = torch.cat([ss.new_zeros((1,)), ss.prod(1).cumsum(0)[:-1]])
        v = torch.randn(B, S, M, C, dtype=torch.float32, device=dev) * 0.5
        loc = torch.rand(B, Q, M, L, P, 2, dtype=torch.float32, device=dev)
        att = torch.softmax(torch.randn(B, Q, M, L*P, dtype=torch.float32, device=dev), dim=-1).view(B, Q, M, L, P)
        for _ in range(5): deformable_attn_msda(v, ss, ls, loc, att)
        torch.npu.synchronize()
        return

    sps, haps = [], []
    for name, B, shapes, Q, M, P, C in cases:
        torch.manual_seed(42)
        L, S = len(shapes), sum(h*w for h,w in shapes)
        ss = torch.tensor(shapes, dtype=torch.int64, device=dev)
        ls = torch.cat([ss.new_zeros((1,)), ss.prod(1).cumsum(0)[:-1]])
        v = torch.randn(B, S, M, C, dtype=torch.float32, device=dev) * 0.5
        loc = torch.rand(B, Q, M, L, P, 2, dtype=torch.float32, device=dev)
        att = torch.softmax(torch.randn(B, Q, M, L*P, dtype=torch.float32, device=dev), dim=-1).view(B, Q, M, L, P)
        ref = ref_eager(v, ss, ls, loc, att)
        got = deformable_attn_msda(v, ss, ls, loc, att)
        torch.npu.synchronize()
        diff = (got - ref).abs().max().item()
        ok = torch.allclose(got, ref, atol=1e-4, rtol=1e-4)
        t_op = bench_us(lambda: deformable_attn_msda(v, ss, ls, loc, att), warmup=6, iters=18)
        t_eg = bench_us(lambda: ref_eager(v, ss, ls, loc, att), warmup=4, iters=12)
        roof = roofline_us(B, S, Q, M, L, P, C)
        sp = t_eg / t_op
        hap = min(100.0, roof / t_op * 100.0)
        sps.append(sp); haps.append(hap)
        print(f"[DEV] {name:24s} | ok={ok} max={diff:.2e} | op={t_op:8.2f}us eager={t_eg:8.2f}us | {sp:6.2f}x | HAP={hap:5.1f}% (roof={roof:.1f}us)")
    print(f"[DEV] Geomean speedup={math.exp(sum(math.log(x) for x in sps)/len(sps)):.3f}x | Geomean HAP={math.exp(sum(math.log(max(x,1e-6)) for x in haps)/len(haps)):.1f}%")

if __name__ == "__main__":
    main()
