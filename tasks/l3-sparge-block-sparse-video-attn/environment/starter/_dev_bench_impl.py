import math, sys, time, torch, torch_npu
from solution import sparge_block_sparse_video_attn

def make_inputs(B, H, S, D, dev, seed=42):
    g = torch.Generator(device="cpu").manual_seed(seed)
    q = (torch.randn(B, H, S, D, generator=g) * 0.5).to(dev, torch.bfloat16).contiguous()
    k = (torch.randn(B, H, S, D, generator=g) * 0.5).to(dev, torch.bfloat16).contiguous()
    v = (torch.randn(B, H, S, D, generator=g) * 0.5).to(dev, torch.bfloat16).contiguous()
    return q, k, v, D ** -0.5

def ref_eager(q, k, v, keep_blocks, sm_scale):
    B, H, S, D = q.shape
    NB = S // 64
    kk = min(keep_blocks, NB)
    qf, kf, vf = q.float(), k.float(), v.float()
    qm = qf.view(B, H, NB, 64, D).mean(dim=3)
    km = kf.view(B, H, NB, 64, D).mean(dim=3)
    b_sc = torch.matmul(qm, km.transpose(-1, -2)) * sm_scale
    sel = torch.argsort(b_sc, dim=-1, descending=True, stable=True)[..., :kk].contiguous()
    kb = kf.view(B, H, NB, 64, D)
    vb = vf.view(B, H, NB, 64, D)
    sel_exp = sel.view(B, H, NB * kk, 1, 1).expand(-1, -1, -1, 64, D)
    k_sel = torch.gather(kb, 2, sel_exp).view(B, H, NB, kk * 64, D)
    v_sel = torch.gather(vb, 2, sel_exp).view(B, H, NB, kk * 64, D)
    q_blk = qf.view(B, H, NB, 64, D)
    scores = torch.matmul(q_blk, k_sel.transpose(-1, -2)) * sm_scale
    p = torch.softmax(scores, dim=-1)
    return torch.matmul(p, v_sel).view(B, H, S, D).to(torch.bfloat16)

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

if __name__ == "__main__":
    dev = torch.device("npu:0")
    all_ok = True
    cases = [
        ("video_b1_h8_s512_d64_k4",   1, 8,  512,  64, 4),
        ("video_b1_h8_s1024_d64_k4",  1, 8, 1024,  64, 4),
        ("video_b1_h8_s1024_d128_k8", 1, 8, 1024, 128, 8),
    ]
    for name, B, H, S, D, kk in cases:
        q, k, v, sc = make_inputs(B, H, S, D, dev)
        ref = ref_eager(q, k, v, kk, sc)
        out = sparge_block_sparse_video_attn(q, k, v, kk, sc)
        torch.npu.synchronize()
        ok, mx, me = check_output(out, ref)
        all_ok = all_ok and ok
        t_op = bench_us(lambda: sparge_block_sparse_video_attn(q, k, v, kk, sc))
        t_eg = bench_us(lambda: ref_eager(q, k, v, kk, sc))
        print(f"{name:28s} ok={ok} max={mx:.5f} mean={me:.6f} op={t_op:.1f}us eager={t_eg:.1f}us sp={t_eg/t_op:.2f}x")
    if not all_ok:
        sys.exit(1)
