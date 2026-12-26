import argparse, math, time
import torch, torch_npu
from solution import mace_symmetric_contraction

HBM_PEAK_BPS = 1.6e12
VEC_FP32_PEAK_FLOPS = 9.2e12

def build_mace_cg_tables(dev):
    inv_s3 = 1.0 / math.sqrt(3.0)
    inv_s5 = 1.0 / math.sqrt(5.0)
    cg2_idx, cg2_path, cg2_val = [], [], []
    cg2_idx.append([0, 0]); cg2_path.append(0); cg2_val.append(1.0)
    for m in (1, 2, 3):
        cg2_idx.append([m, m]); cg2_path.append(1); cg2_val.append(inv_s3)
    for m in (4, 5, 6, 7, 8):
        cg2_idx.append([m, m]); cg2_path.append(2); cg2_val.append(inv_s5)

    cg3_idx, cg3_path, cg3_val = [], [], []
    cg3_idx.append([0, 0, 0]); cg3_path.append(0); cg3_val.append(1.0)
    for m in (1, 2, 3):
        cg3_idx.append([0, m, m]); cg3_path.append(1); cg3_val.append(inv_s3)
    for m in (4, 5, 6, 7, 8):
        cg3_idx.append([0, m, m]); cg3_path.append(2); cg3_val.append(inv_s5)
    cg_112 = [
        (1, 1, 6, -0.408248290464), (1, 1, 8, -0.707106781187),
        (1, 2, 5,  0.707106781187), (1, 3, 4,  0.707106781187),
        (2, 1, 5,  0.707106781187), (2, 2, 6,  0.816496580928),
        (2, 3, 7,  0.707106781187), (3, 1, 4,  0.707106781187),
        (3, 2, 7,  0.707106781187), (3, 3, 6, -0.408248290464),
        (3, 3, 8,  0.707106781187),
    ]
    for m1, m2, m3, v in cg_112:
        cg3_idx.append([m1, m2, m3]); cg3_path.append(3); cg3_val.append(v * inv_s5)
    cg_222 = [
        (4, 4, 6,  0.534522483825), (4, 5, 7, -0.462910049886),
        (4, 6, 4,  0.534522483825), (4, 7, 5, -0.462910049886),
        (5, 4, 7, -0.462910049886), (5, 5, 6, -0.267261241912),
        (5, 5, 8,  0.462910049886), (5, 6, 5, -0.267261241912),
        (5, 7, 4, -0.462910049886), (5, 8, 5,  0.462910049886),
        (6, 4, 4,  0.534522483825), (6, 5, 5, -0.267261241912),
        (6, 6, 6, -0.534522483825), (6, 7, 7, -0.267261241912),
        (6, 8, 8,  0.534522483825), (7, 4, 5, -0.462910049886),
        (7, 5, 4, -0.462910049886), (7, 6, 7, -0.267261241912),
        (7, 7, 6, -0.267261241912), (7, 7, 8, -0.462910049886),
        (7, 8, 7, -0.462910049886), (8, 5, 5,  0.462910049886),
        (8, 6, 8,  0.534522483825), (8, 7, 7, -0.462910049886),
        (8, 8, 6,  0.534522483825),
    ]
    for m1, m2, m3, v in cg_222:
        cg3_idx.append([m1, m2, m3]); cg3_path.append(4); cg3_val.append(v * inv_s5)
    return (
        torch.tensor(cg3_idx, dtype=torch.int32, device=dev).contiguous(),
        torch.tensor(cg3_path, dtype=torch.int32, device=dev).contiguous(),
        torch.tensor(cg3_val, dtype=torch.float32, device=dev).contiguous(),
        torch.tensor(cg2_idx, dtype=torch.int32, device=dev).contiguous(),
        torch.tensor(cg2_path, dtype=torch.int32, device=dev).contiguous(),
        torch.tensor(cg2_val, dtype=torch.float32, device=dev).contiguous(),
    )

def make_mace_inputs(N, C, seed, dev):
    S, K3, K2 = 4, 5, 3
    g = torch.Generator(device="cpu").manual_seed(seed)
    node_feats = (torch.randn((N, C, 9), generator=g) * 0.4).to(dev).contiguous()
    node_species = torch.randint(0, S, (N,), generator=g, dtype=torch.int32).to(dev).contiguous()
    w3 = (torch.randn((S, K3, C), generator=g) * 0.25).to(dev).contiguous()
    w2 = (torch.randn((S, K2, C), generator=g) * 0.25).to(dev).contiguous()
    w1 = (torch.randn((S, C), generator=g) * 0.25).to(dev).contiguous()
    return (node_feats, node_species, w3, w2, w1) + build_mace_cg_tables(dev)

def ref_eager(node_feats, node_species, w3, w2, w1, cg3_idx, cg3_path, cg3_val, cg2_idx, cg2_path, cg2_val):
    N, C, _ = node_feats.shape
    if N == 0:
        return torch.empty((0, C), dtype=torch.float32, device=node_feats.device)
    sp = node_species.long()
    out = w1[sp] * node_feats[:, :, 0]
    a2_1 = node_feats[:, :, cg2_idx[:, 0].long()]
    a2_2 = node_feats[:, :, cg2_idx[:, 1].long()]
    w2_sel = w2[sp][:, cg2_path.long(), :].permute(0, 2, 1)
    out = out + (a2_1 * a2_2 * w2_sel * cg2_val.view(1, 1, -1)).sum(dim=-1)
    a3_1 = node_feats[:, :, cg3_idx[:, 0].long()]
    a3_2 = node_feats[:, :, cg3_idx[:, 1].long()]
    a3_3 = node_feats[:, :, cg3_idx[:, 2].long()]
    w3_sel = w3[sp][:, cg3_path.long(), :].permute(0, 2, 1)
    out = out + (a3_1 * a3_2 * a3_3 * w3_sel * cg3_val.view(1, 1, -1)).sum(dim=-1)
    return out

def roofline_us(N, C, S=4, K3=5, K2=3, P3=45, P2=9):
    bytes_rw = (N * C * 9 + N * C + N + S * (K3 + K2 + 1) * C + P3 * 5 + P2 * 4) * 4.0
    flops = N * C * (P3 * 4 + K3 * 2 + P2 * 3 + K2 * 2 + 2.0)
    return max(bytes_rw / HBM_PEAK_BPS, flops / VEC_FP32_PEAK_FLOPS) * 1e6

def bench_us(fn, warmup=5, iters=15):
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
        ("mace_sym_n512_c64",   512,  64),
        ("mace_sym_n1024_c128", 1024, 128),
        ("mace_sym_n2048_c128", 2048, 128),
    ]
    if args.profile:
        inps = make_mace_inputs(1024, 128, 42, dev)
        for _ in range(4): mace_symmetric_contraction(*inps)
        torch.npu.synchronize()
        return
    sps, haps = [], []
    for idx, (name, N, C) in enumerate(cases):
        inps = make_mace_inputs(N, C, 42 + idx, dev)
        y_ref = ref_eager(*inps)
        y_op = mace_symmetric_contraction(*inps)
        torch.npu.synchronize()
        diff = (y_op - y_ref).abs().max().item()
        ok = torch.allclose(y_op, y_ref, atol=1e-4, rtol=1e-4)
        t_op = bench_us(lambda: mace_symmetric_contraction(*inps))
        t_eg = bench_us(lambda: ref_eager(*inps), warmup=3, iters=10)
        roof = roofline_us(N, C)
        sp = t_eg / t_op
        hap = min(100.0, roof / t_op * 100.0)
        sps.append(sp); haps.append(hap)
        print(f"[DEV] {name:24s} | ok={ok} diff={diff:.2e} | op={t_op:9.2f}us eager={t_eg:9.2f}us | {sp:6.2f}x | HAP={hap:5.1f}% (roof={roof:.1f}us)")
    print(f"[DEV] Geomean speedup={math.exp(sum(math.log(x) for x in sps)/len(sps)):.3f}x | Geomean HAP={math.exp(sum(math.log(max(x,1e-6)) for x in haps)/len(haps)):.1f}%")

if __name__ == "__main__":
    main()
