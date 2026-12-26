import argparse, math, time
import torch, torch_npu
from solution import shake_bond_constraints

HBM_PEAK_BPS = 1.6e12
VEC_FP32_PEAK_FLOPS = 9.2e12

def make_shake_inputs(B, M, n_iters, seed, dev):
    g = torch.Generator(device="cpu").manual_seed(seed)
    base = torch.tensor([
        [ 0.0,  0.0,  0.0],
        [ 1.0,  0.0,  0.0],
        [ 0.5,  0.8660254, 0.0],
        [ 0.5,  0.2886751, 0.8164966],
    ], dtype=torch.float32)
    shift = torch.randn((B, 1, 3), generator=g) * 5.0
    jitter = torch.randn((B, 4, 3), generator=g) * 0.04
    pos_old = (base.unsqueeze(0) + shift + jitter).to(dev).contiguous()
    step = torch.randn((B, 4, 3), generator=g) * 0.06
    pos_unc = (pos_old + step.to(dev)).contiguous()
    inv_mass = (torch.rand((B, 4), generator=g) * 0.8 + 0.2).to(dev).contiguous()
    if M == 3:
        pairs = [[0, 1], [0, 2], [0, 3]]
    else:
        pairs = [[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]]
    bond_pairs = torch.tensor(pairs, dtype=torch.int32, device=dev).contiguous()
    d2_list = []
    for a, b in pairs:
        diff = pos_old[:, a, :] - pos_old[:, b, :]
        d2_list.append((diff * diff).sum(dim=-1))
    bond_len_sq = torch.stack(d2_list, dim=-1).contiguous()
    return pos_old, pos_unc, inv_mass, bond_pairs, bond_len_sq, n_iters

def ref_eager(pos_old, pos_unc, inv_mass, bond_pairs, bond_len_sq, n_iters):
    B = pos_old.shape[0]
    if B == 0:
        return torch.empty((0, 4, 3), dtype=torch.float32, device=pos_old.device)
    r = pos_unc.clone()
    pairs = bond_pairs.cpu().tolist()
    r_old = [pos_old[:, a, :] - pos_old[:, b, :] for a, b in pairs]
    for _ in range(n_iters):
        for k, (a, b) in enumerate(pairs):
            dr = r[:, a, :] - r[:, b, :]
            diff = bond_len_sq[:, k] - (dr * dr).sum(dim=-1)
            dot = (dr * r_old[k]).sum(dim=-1).clamp(min=1e-6)
            im_a = inv_mass[:, a]
            im_b = inv_mass[:, b]
            lam = diff / (2.0 * (im_a + im_b) * dot)
            r[:, a, :] = r[:, a, :] + (lam * im_a).unsqueeze(-1) * r_old[k]
            r[:, b, :] = r[:, b, :] - (lam * im_b).unsqueeze(-1) * r_old[k]
    return r

def roofline_us(B, M, n_iters):
    bytes_rw = (B * (12 + 12 + 4 + M + 12) + M * 2) * 4.0
    flops = B * (M * 3.0 + n_iters * M * 24.0)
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
        ("shake_b4k_m6_i10",   4096, 6, 10),
        ("shake_b16k_m6_i12", 16384, 6, 12),
        ("shake_b32k_m6_i15", 32768, 6, 15),
    ]
    if args.profile:
        inps = make_shake_inputs(16384, 6, 12, 42, dev)
        for _ in range(4): shake_bond_constraints(*inps)
        torch.npu.synchronize()
        return
    sps, haps = [], []
    for idx, (name, B, M, n_iters) in enumerate(cases):
        inps = make_shake_inputs(B, M, n_iters, 42 + idx, dev)
        y_ref = ref_eager(*inps)
        y_op = shake_bond_constraints(*inps)
        torch.npu.synchronize()
        diff = (y_op - y_ref).abs().max().item()
        ok = torch.allclose(y_op, y_ref, atol=1e-4, rtol=1e-4)
        t_op = bench_us(lambda: shake_bond_constraints(*inps))
        t_eg = bench_us(lambda: ref_eager(*inps), warmup=2, iters=6)
        roof = roofline_us(B, M, n_iters)
        sp = t_eg / t_op
        hap = min(100.0, roof / t_op * 100.0)
        sps.append(sp); haps.append(hap)
        print(f"[DEV] {name:24s} | ok={ok} diff={diff:.2e} | op={t_op:9.2f}us eager={t_eg:9.2f}us | {sp:6.2f}x | HAP={hap:5.1f}% (roof={roof:.1f}us)")
    print(f"[DEV] Geomean speedup={math.exp(sum(math.log(x) for x in sps)/len(sps)):.3f}x | Geomean HAP={math.exp(sum(math.log(max(x,1e-6)) for x in haps)/len(haps)):.1f}%")

if __name__ == "__main__":
    main()
