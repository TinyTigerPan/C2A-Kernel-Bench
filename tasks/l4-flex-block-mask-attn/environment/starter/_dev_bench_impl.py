import argparse, math, time, torch, torch_npu
from solution import flex_block_mask_attn

HBM_PEAK_BPS = 1.6e12
CUBE_PEAK_FLOPS = 313.0e12

def make_radial_csr_mask(B, H, S, dev="npu:0"):
    n_blks = S // 64
    num_blks = torch.zeros((B, H, n_blks), dtype=torch.int32)
    lists = []
    max_k = 1
    for b in range(B):
        for h in range(H):
            local_r = 1 + (h % 2)
            stride = 4 if n_blks >= 16 else 3
            for qb in range(n_blks):
                sel = sorted({kb for kb in range(n_blks) if abs(kb - qb) <= local_r or kb == 0 or (kb % stride == (h % stride))})
                num_blks[b, h, qb] = len(sel)
                max_k = max(max_k, len(sel))
                lists.append((b, h, qb, sel))
    indices = torch.zeros((B, H, n_blks, max_k), dtype=torch.int32)
    for b, h, qb, sel in lists:
        indices[b, h, qb, :len(sel)] = torch.tensor(sel, dtype=torch.int32)
    return num_blks.to(dev), indices.to(dev)

def ref_eager(q, k, v, kv_num_blocks, kv_indices, alibi_slopes, sm_scale=None):
    B, H, S, D = q.shape
    if sm_scale is None: sm_scale = D ** -0.5
    n_blks = S // 64
    mask_blk = torch.zeros((B, H, n_blks, n_blks), dtype=torch.bool, device=q.device)
    max_k = kv_indices.size(-1)
    k_rng = torch.arange(max_k, device=q.device)[None, None, None, :]
    valid = k_rng < kv_num_blocks.unsqueeze(-1)
    b_idx = torch.arange(B, device=q.device)[:, None, None, None].expand(B, H, n_blks, max_k)
    h_idx = torch.arange(H, device=q.device)[None, :, None, None].expand(B, H, n_blks, max_k)
    q_idx = torch.arange(n_blks, device=q.device)[None, None, :, None].expand(B, H, n_blks, max_k)
    mask_blk[b_idx[valid], h_idx[valid], q_idx[valid], kv_indices[valid].long()] = True
    mask_tok = mask_blk.repeat_interleave(64, dim=-2).repeat_interleave(64, dim=-1)
    pos = torch.arange(S, device=q.device, dtype=torch.float32)
    dist = (pos[:, None] - pos[None, :]).abs()
    qf, kf, vf = q.float(), k.float(), v.float()
    scores = torch.matmul(qf, kf.transpose(-1, -2)) * sm_scale - alibi_slopes[None, :, None, None] * dist[None, None, :, :]
    scores = scores.masked_fill(~mask_tok, float("-inf"))
    probs = torch.nan_to_num(torch.softmax(scores, dim=-1), nan=0.0)
    return torch.matmul(probs, vf).to(torch.bfloat16)

def roofline_us(B, H, S, D, kv_num_blocks, kv_indices):
    total_pairs = float(kv_num_blocks.sum().item())
    flops = 4.0 * total_pairs * 64.0 * 64.0 * D
    bytes_rw = 4.0 * B * H * S * D * 2.0 + kv_indices.numel() * 4.0
    return max(bytes_rw / HBM_PEAK_BPS, flops / CUBE_PEAK_FLOPS) * 1e6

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
        ("dit_b1_h8_s512_d64",   1,  8,  512,  64),
        ("dit_b1_h12_s1024_d64", 1, 12, 1024,  64),
        ("dit_b1_h8_s1024_d128", 1,  8, 1024, 128),
    ]
    if args.profile:
        B, H, S, D = 1, 12, 1024, 64
        q = torch.randn(B, H, S, D, dtype=torch.bfloat16, device=dev)
        k = torch.randn(B, H, S, D, dtype=torch.bfloat16, device=dev)
        v = torch.randn(B, H, S, D, dtype=torch.bfloat16, device=dev) * 0.3
        kn, ki = make_radial_csr_mask(B, H, S, dev)
        slopes = (2.0 ** (-8.0 * torch.arange(1, H + 1, dtype=torch.float32, device=dev) / H)) * 0.1
        for _ in range(5): flex_block_mask_attn(q, k, v, kn, ki, slopes)
        torch.npu.synchronize()
        return

    sps, haps = [], []
    for name, B, H, S, D in cases:
        torch.manual_seed(42)
        q = torch.randn(B, H, S, D, dtype=torch.bfloat16, device=dev)
        k = torch.randn(B, H, S, D, dtype=torch.bfloat16, device=dev)
        v = torch.randn(B, H, S, D, dtype=torch.bfloat16, device=dev) * 0.3
        kn, ki = make_radial_csr_mask(B, H, S, dev)
        slopes = (2.0 ** (-8.0 * torch.arange(1, H + 1, dtype=torch.float32, device=dev) / H)) * 0.1
        ref = ref_eager(q, k, v, kn, ki, slopes)
        got = flex_block_mask_attn(q, k, v, kn, ki, slopes)
        torch.npu.synchronize()
        meta_ok = (isinstance(got, torch.Tensor) and tuple(got.shape) == tuple(q.shape)
                   and got.dtype == torch.bfloat16 and got.device == q.device
                   and torch.isfinite(got).all().item())
        if meta_ok:
            d = got.float() - ref.float()
            diff = d.abs().max().item()
            rel_l2 = d.norm().item() / max(ref.float().norm().item(), 1e-8)
            ok = torch.allclose(got.float(), ref.float(), atol=2.5e-2, rtol=2.5e-2) and (rel_l2 < 3e-2)
        else:
            diff, rel_l2, ok = float("inf"), float("inf"), False
        t_op = bench_us(lambda: flex_block_mask_attn(q, k, v, kn, ki, slopes), warmup=3, iters=10)
        t_eg = bench_us(lambda: ref_eager(q, k, v, kn, ki, slopes), warmup=2, iters=5)
        roof = roofline_us(B, H, S, D, kn, ki)
        sp = t_eg / t_op
        hap = min(100.0, roof / t_op * 100.0)
        sps.append(sp); haps.append(hap)
        print(f"[DEV] {name:24s} | ok={ok} max={diff:.2e} rel_l2={rel_l2:.2e} | op={t_op:8.2f}us eager={t_eg:9.2f}us | {sp:6.2f}x | HAP={hap:5.1f}% (roof={roof:.1f}us)")
    print(f"[DEV] Geomean speedup={math.exp(sum(math.log(x) for x in sps)/len(sps)):.3f}x | Geomean HAP={math.exp(sum(math.log(max(x,1e-6)) for x in haps)/len(haps)):.1f}%")

if __name__ == "__main__":
    main()
