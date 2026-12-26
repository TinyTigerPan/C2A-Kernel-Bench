import argparse, math, time, torch, torch_npu
import torch.nn.functional as F
from solution import forward

BLOCK = 16
TOPK = 8
HBM_PEAK_BPS = 1.6e12
CUBE_PEAK_FLOPS = 313.0e12

def _pool(x):
    length = x.shape[-2]
    padded = F.pad(x, (0, 0, 0, -length % BLOCK))
    sums = padded.unflatten(-2, (-1, BLOCK)).sum(-2)
    counts = (length - torch.arange(0, length, BLOCK, device=x.device)).clamp(max=BLOCK)
    return sums / counts[:, None]

def _children(ids):
    offsets = torch.arange(BLOCK, device=ids.device)
    return (ids[..., None] * BLOCK + offsets).flatten(-2)

def ref_eager(q, k, v):
    batch, heads, length, dim = q.shape
    q, k, v = [x.flatten(0, 1).float() for x in (q, k, v)]
    q1, k1, v1 = map(_pool, (q, k, v))
    q2, k2, v2 = map(_pool, (q1, k1, v1))
    coarse = q2 @ k2.transpose(-1, -2)
    parents = coarse.argsort(descending=True, stable=True)[..., :TOPK]
    rows = torch.arange(batch * heads, device=q.device)[:, None, None]
    qblocks = F.pad(q, (0, 0, 0, -length % BLOCK)).unflatten(-2, (-1, BLOCK))
    output = torch.empty_like(qblocks)
    for start in range(0, q1.shape[1], 16):
        block = torch.arange(start, min(start + 16, q1.shape[1]), device=q.device)
        mids = _children(parents[:, block // BLOCK]).sort().values
        mid_valid = mids < k1.shape[1]
        mid_index = mids.clamp(max=k1.shape[1] - 1)
        mid_k = k1[rows, mid_index]
        scores = (q1[:, block, None, :] @ mid_k.transpose(-1, -2)).squeeze(-2)
        order = scores.masked_fill(~mid_valid, -torch.inf).argsort(descending=True, stable=True)
        fine = _children(mids.gather(-1, order[..., :TOPK]))
        fine_index = fine.clamp(max=length - 1)
        shape = (batch * heads, len(block), -1, dim)
        keys = torch.cat((k[rows, fine_index], mid_k, k2[:, None].expand(shape)), -2)
        vals = torch.cat((v[rows, fine_index], v1[rows, mid_index], v2[:, None].expand(shape)), -2)
        upper = torch.arange(k2.shape[1], device=q.device)
        weights = torch.cat((
            (fine < length).float(),
            (length - mids * BLOCK).clamp(0, BLOCK),
            (length - upper * BLOCK**2).clamp(0, BLOCK**2).expand(*fine.shape[:-1], -1),
        ), -1)
        logits = (qblocks[:, block] @ keys.transpose(-1, -2)) / math.sqrt(dim)
        probs = (logits + weights.log().unsqueeze(-2)).softmax(-1)
        output[:, block] = probs @ vals
    return output.flatten(1, 2)[:, :length].reshape(batch, heads, length, dim).to(torch.bfloat16).contiguous()

def make_video_qkv(B, H, N, D, seed, dev):
    torch.manual_seed(seed)
    m1 = max(1, (N + 15) // 16)
    base = torch.randn(B, H, m1, 1, D, device=dev) * 0.6
    q = (base.repeat(1, 1, 1, 16, 1).reshape(B, H, -1, D)[:, :, :N, :] + torch.randn(B, H, N, D, device=dev) * 0.4).to(torch.bfloat16).contiguous()
    k = (base.repeat(1, 1, 1, 16, 1).reshape(B, H, -1, D)[:, :, :N, :] + torch.randn(B, H, N, D, device=dev) * 0.4).to(torch.bfloat16).contiguous()
    v = (torch.randn(B, H, N, D, device=dev) * 0.5).to(torch.bfloat16).contiguous()
    return q, k, v

def roofline_us(B, H, N, D=128):
    m1 = (N + 15) // 16
    m2 = (m1 + 15) // 16
    k_eff = min(N, 128) + min(m1, 128) + m2
    flops = 4.0 * B * H * N * k_eff * D
    bytes_rw = 4.0 * B * H * N * D * 2.0
    return max(bytes_rw / HBM_PEAK_BPS, flops / CUBE_PEAK_FLOPS) * 1e6

def bench_us(fn, warmup=2, iters=6):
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
        ("wan_192x320_9f_n720",    1, 12,   720, 128),
        ("wan_256x448_17f_n2240",  1, 12,  2240, 128),
        ("wan_256x448_33f_n4032",  1, 12,  4032, 128),
    ]
    if args.profile:
        q, k, v = make_video_qkv(1, 12, 2240, 128, 2027, dev)
        for _ in range(3): forward(q, k, v)
        torch.npu.synchronize()
        return

    sps, haps = [], []
    for idx, (name, B, H, N, D) in enumerate(cases):
        q, k, v = make_video_qkv(B, H, N, D, 2026 + idx, dev)
        y_ref = ref_eager(q, k, v)
        y_op = forward(q, k, v)
        torch.npu.synchronize()
        diff = (y_op.float() - y_ref.float()).abs().max().item()
        rel_l2 = ((y_op.float() - y_ref.float()).norm() / y_ref.float().norm().clamp_min(1e-8)).item()
        ok = torch.allclose(y_op.float(), y_ref.float(), atol=0.012, rtol=0.025) and (rel_l2 <= 0.008)
        t_op = bench_us(lambda: forward(q, k, v))
        t_eg = bench_us(lambda: ref_eager(q, k, v), warmup=1, iters=4)
        roof = roofline_us(B, H, N, D)
        sp = t_eg / t_op
        hap = min(100.0, roof / t_op * 100.0)
        sps.append(sp); haps.append(hap)
        print(f"[DEV] {name:24s} | ok={ok} max={diff:.2e} relL2={rel_l2:.2e} | op={t_op:8.1f}us eager={t_eg:9.1f}us | {sp:6.2f}x | HAP={hap:5.2f}% (roof={roof:.1f}us)")
    print(f"[DEV] Geomean speedup={math.exp(sum(math.log(x) for x in sps)/len(sps)):.3f}x | Geomean HAP={math.exp(sum(math.log(max(x,1e-6)) for x in haps)/len(haps)):.2f}%")

if __name__ == "__main__":
    main()
