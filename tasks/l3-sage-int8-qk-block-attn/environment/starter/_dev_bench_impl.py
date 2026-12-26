import math, sys, time, torch, torch_npu
from solution import sage_int8_qk_block_attn

def make_inputs(B, H, S, D, dev, seed=42):
    g = torch.Generator(device="cpu").manual_seed(seed)
    q = (torch.randn(B, H, S, D, generator=g) * 0.5).to(dev, torch.bfloat16).contiguous()
    k = (torch.randn(B, H, S, D, generator=g) * 0.5 + 1.5).to(dev, torch.bfloat16).contiguous()
    v = (torch.randn(B, H, S, D, generator=g) * 0.5).to(dev, torch.bfloat16).contiguous()
    return q, k, v, D ** -0.5

def ref_eager(q, k, v, sm_scale):
    B, H, S, D = q.shape
    NB = S // 64
    qf, kf, vf = q.float(), k.float(), v.float()
    k_sm = kf - kf.mean(dim=-2, keepdim=True)
    qb = qf.view(B, H, NB, 64, D)
    kb = k_sm.view(B, H, NB, 64, D)
    sq = qb.abs().amax(dim=(-2, -1), keepdim=True).clamp(min=1e-7) / 127.0
    sk = kb.abs().amax(dim=(-2, -1), keepdim=True).clamp(min=1e-7) / 127.0
    qi = torch.round(qb / sq).clamp(-127, 127).to(torch.int8)
    ki = torch.round(kb / sk).clamp(-127, 127).to(torch.int8)
    s_i32 = torch.matmul(qi.view(B, H, S, D).float(), ki.view(B, H, S, D).float().transpose(-1, -2))
    sq_e = sq.squeeze(-1).repeat_interleave(64, dim=-2).squeeze(-1)
    sk_e = sk.squeeze(-1).repeat_interleave(64, dim=-2).squeeze(-1)
    scores = s_i32 * (sm_scale * sq_e.unsqueeze(-1) * sk_e.unsqueeze(-2))
    p = torch.softmax(scores, dim=-1)
    return torch.matmul(p, vf).to(torch.bfloat16)

def bench_us(fn, warmup=3, iters=10):
    for _ in range(warmup): fn()
    torch.npu.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters): fn()
    torch.npu.synchronize()
    return (time.perf_counter() - t0) / iters * 1e6

def check_output(out, ref, max_tol=2e-2, mean_tol=2e-3):
    if (not isinstance(out, torch.Tensor) or out.shape != ref.shape
            or out.dtype != torch.bfloat16 or out.device != ref.device
            or not torch.isfinite(out).all().item()):
        return False, float("inf"), float("inf")
    diff = (out.float() - ref.float()).abs()
    mx, me = diff.max().item(), diff.mean().item()
    return (mx <= max_tol and me <= mean_tol), mx, me

def make_outlier_q_case(dev):
    B, H, S, D = 1, 2, 128, 64
    q = torch.full((B, H, S, D), 0.25, dtype=torch.bfloat16, device=dev)
    q[:, :, 0, 0] = 127.0
    k = torch.empty((B, H, S, D), dtype=torch.bfloat16, device=dev)
    k[:, :, :64, :] = 20.0
    k[:, :, 64:, :] = 12.0
    v = torch.empty((B, H, S, D), dtype=torch.bfloat16, device=dev)
    v[:, :, :64, :] = 3.0
    v[:, :, 64:, :] = -3.0
    return q.contiguous(), k.contiguous(), v.contiguous(), 0.25

if __name__ == "__main__":
    dev = torch.device("npu:0")
    all_ok = True
    qe, ke, ve, sce = make_outlier_q_case(dev)
    re = ref_eager(qe, ke, ve, sce)
    oe = sage_int8_qk_block_attn(qe, ke, ve, sce)
    torch.npu.synchronize()
    oke, mxe, mee = check_output(oe, re)
    all_ok = all_ok and oke
    print(f"{'outlier_q_block_dyn':24s} ok={oke} max={mxe:.5f} mean={mee:.6f}")

    cases = [
        ("dit_b1_h8_s256_d64",  1, 8,  256,  64),
        ("dit_b1_h8_s512_d128", 1, 8,  512, 128),
        ("dit_b2_h8_s1024_d64", 2, 8, 1024,  64),
    ]
    for name, B, H, S, D in cases:
        q, k, v, sc = make_inputs(B, H, S, D, dev)
        ref = ref_eager(q, k, v, sc)
        out = sage_int8_qk_block_attn(q, k, v, sc)
        torch.npu.synchronize()
        ok, mx, me = check_output(out, ref)
        all_ok = all_ok and ok
        t_op = bench_us(lambda: sage_int8_qk_block_attn(q, k, v, sc))
        t_eg = bench_us(lambda: ref_eager(q, k, v, sc))
        print(f"{name:24s} ok={ok} max={mx:.5f} mean={me:.6f} op={t_op:.1f}us eager={t_eg:.1f}us sp={t_eg/t_op:.2f}x")
    if not all_ok:
        sys.exit(1)
