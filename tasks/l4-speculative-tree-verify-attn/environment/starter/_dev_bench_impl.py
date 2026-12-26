import math, time
import torch, torch_npu
from solution import speculative_tree_verify_attn

HBM_PEAK_BPS = 1.6e12
CUBE_PEAK_FLOPS = 313.0e12

def make_inputs(B, H_q, H_kv, S_ctx, T_tree, D=128, seed=42, dev=None):
    g = torch.Generator(device="cpu").manual_seed(seed)
    q = (torch.randn(B, H_q, T_tree, D, generator=g) * 0.5).to(torch.bfloat16).to(dev).contiguous()
    k_ctx = (torch.randn(B, H_kv, S_ctx, D, generator=g) * 0.5).to(torch.bfloat16).to(dev).contiguous()
    v_ctx = (torch.randn(B, H_kv, S_ctx, D, generator=g) * 0.5).to(torch.bfloat16).to(dev).contiguous()
    k_tree = (torch.randn(B, H_kv, T_tree, D, generator=g) * 0.5).to(torch.bfloat16).to(dev).contiguous()
    v_tree = (torch.randn(B, H_kv, T_tree, D, generator=g) * 0.5).to(torch.bfloat16).to(dev).contiguous()
    n_words = (T_tree + 31) // 32
    bits = torch.zeros((B, T_tree, n_words), dtype=torch.int32)
    for b in range(B):
        parents = [0]
        for i in range(1, T_tree):
            lo = max(0, i - 6)
            parents.append(int(torch.randint(lo, i, (1,), generator=g).item()))
        for i in range(T_tree):
            cur = i
            while True:
                bits[b, i, cur >> 5] |= (1 << (cur & 31))
                if cur == 0: break
                cur = parents[cur]
    sm_scale = 1.0 / math.sqrt(D)
    return q, k_ctx, v_ctx, k_tree, v_tree, bits.to(dev).contiguous(), sm_scale

def ref_eager(q, k_ctx, v_ctx, k_tree, v_tree, tree_mask_bits, sm_scale):
    B, H_q, T_tree, D = q.shape
    H_kv, S_ctx = k_ctx.shape[1], k_ctx.shape[2]
    gqa = H_q // H_kv
    j = torch.arange(T_tree, dtype=torch.int64, device=q.device)
    words = tree_mask_bits[:, :, j // 32].to(torch.int64)
    words_u = torch.where(words < 0, words + 4294967296, words)
    pow2 = torch.tensor([1 << (k & 31) for k in range(T_tree)], dtype=torch.int64, device=q.device)
    tmask = (torch.div(words_u, pow2, rounding_mode="floor") % 2) != 0
    k_all = torch.cat([k_ctx, k_tree], dim=2).float().repeat_interleave(gqa, dim=1)
    v_all = torch.cat([v_ctx, v_tree], dim=2).float().repeat_interleave(gqa, dim=1)
    scores = torch.matmul(q.float(), k_all.transpose(-1, -2)) * sm_scale
    full_mask = torch.cat([torch.ones((B, T_tree, S_ctx), dtype=torch.bool, device=q.device), tmask], dim=-1)
    probs = torch.softmax(scores.masked_fill(~full_mask.unsqueeze(1), -float("inf")), dim=-1)
    return torch.matmul(probs, v_all).to(torch.bfloat16).contiguous()

def roofline_us(B, H_q, H_kv, S_ctx, T_tree, D=128):
    bytes_rw = (2 * B * H_q * T_tree * D + 2 * B * H_kv * (S_ctx + T_tree) * D) * 2.0
    flops = 4.0 * B * H_q * T_tree * (S_ctx + T_tree) * D
    return max(bytes_rw / HBM_PEAK_BPS, flops / CUBE_PEAK_FLOPS) * 1e6

def bench_us(fn, warmup=2, iters=6):
    for _ in range(warmup): fn()
    torch.npu.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters): fn()
    torch.npu.synchronize()
    return (time.perf_counter() - t0) / iters * 1e6

if __name__ == "__main__":
    dev = torch.device("npu:0")
    cases = [
        ("spec_b2_ctx512_t32",  2, 32, 8,  512, 32),
        ("spec_b4_ctx1024_t32", 4, 32, 8, 1024, 32),
        ("spec_b4_ctx2048_t64", 4, 32, 8, 2048, 64),
    ]
    for idx, (name, B, H_q, H_kv, S_ctx, T_tree) in enumerate(cases):
        inp = make_inputs(B, H_q, H_kv, S_ctx, T_tree, seed=300 + idx, dev=dev)
        y_r = ref_eager(*inp)
        y_o = speculative_tree_verify_attn(*inp)
        torch.npu.synchronize()
        mx = (y_o.float() - y_r.float()).abs().max().item()
        t_op = bench_us(lambda: speculative_tree_verify_attn(*inp))
        t_eg = bench_us(lambda: ref_eager(*inp), warmup=1, iters=4)
        roof = roofline_us(B, H_q, H_kv, S_ctx, T_tree)
        print(f"[DEV] {name:24s} | max={mx:.2e} | op={t_op:8.1f}us eager={t_eg:9.1f}us | {t_eg/t_op:6.2f}x | HAP={min(100.0, roof/t_op*100.0):5.2f}%")
