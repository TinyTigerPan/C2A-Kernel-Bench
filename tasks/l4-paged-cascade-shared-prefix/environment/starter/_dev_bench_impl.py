import math, time
import torch, torch_npu
from solution import paged_cascade_shared_prefix

HBM_PEAK_BPS = 1.6e12
CUBE_PEAK_FLOPS = 313.0e12

def make_inputs(B, H_q, H_kv, D, S_pre, max_suf, page_size=16, seed=42, dev=None):
    g = torch.Generator(device="cpu").manual_seed(seed)
    q = (torch.randn(B, H_q, D, generator=g) * 0.5).to(torch.bfloat16).to(dev).contiguous()
    prefix_k = (torch.randn(S_pre, H_kv, D, generator=g) * 0.5).to(torch.bfloat16).to(dev).contiguous()
    prefix_v = (torch.randn(S_pre, H_kv, D, generator=g) * 0.5).to(torch.bfloat16).to(dev).contiguous()
    suffix_lens = torch.randint(0, max_suf + 1, (B,), generator=g, dtype=torch.int32)
    if B >= 2 and max_suf > 0:
        suffix_lens[0] = max_suf
        suffix_lens[1] = max(1, max_suf // 3)
    max_pages = max(1, (max_suf + page_size - 1) // page_size)
    num_pages = B * max_pages + 4
    perm = torch.randperm(num_pages, generator=g, dtype=torch.int32)
    page_table = perm[:B * max_pages].reshape(B, max_pages).contiguous().to(dev)
    suffix_k_cache = (torch.randn(num_pages, page_size, H_kv, D, generator=g) * 0.5).to(torch.bfloat16).to(dev).contiguous()
    suffix_v_cache = (torch.randn(num_pages, page_size, H_kv, D, generator=g) * 0.5).to(torch.bfloat16).to(dev).contiguous()
    sm_scale = 1.0 / math.sqrt(D)
    return q, prefix_k, prefix_v, suffix_k_cache, suffix_v_cache, page_table, suffix_lens.to(dev).contiguous(), sm_scale

def ref_eager(q, prefix_k, prefix_v, suffix_k_cache, suffix_v_cache, page_table, suffix_lens, sm_scale):
    B, H_q, D = q.shape
    S_pre, H_kv, _ = prefix_k.shape
    page_size = suffix_k_cache.shape[1]
    gqa = H_q // H_kv
    out = torch.zeros((B, H_q, D), dtype=torch.float32, device=q.device)
    q_f = q.float().view(B, H_kv, gqa, D)
    sl_list = suffix_lens.tolist()
    for b in range(B):
        sl = sl_list[b]
        if S_pre + sl == 0:
            continue
        ks, vs = [], []
        if S_pre > 0:
            ks.append(prefix_k.float()); vs.append(prefix_v.float())
        if sl > 0:
            n_pg = (sl + page_size - 1) // page_size
            pids = page_table[b, :n_pg].long()
            ks.append(suffix_k_cache[pids].reshape(n_pg * page_size, H_kv, D)[:sl].float())
            vs.append(suffix_v_cache[pids].reshape(n_pg * page_size, H_kv, D)[:sl].float())
        k_all = torch.cat(ks, dim=0).permute(1, 0, 2)
        v_all = torch.cat(vs, dim=0).permute(1, 0, 2)
        probs = torch.softmax(torch.matmul(q_f[b], k_all.transpose(-1, -2)) * sm_scale, dim=-1)
        out[b] = torch.matmul(probs, v_all).reshape(H_q, D)
    return out.to(torch.bfloat16).contiguous()

def roofline_us(B, H_q, H_kv, D, S_pre, sum_suf):
    bytes_rw = (2 * S_pre * H_kv * D + 2 * sum_suf * H_kv * D + 2 * B * H_q * D) * 2.0
    flops = 4.0 * H_q * D * (B * S_pre + sum_suf)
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
        ("cascade_b16_pre512_suf128",  16, 32, 8, 128,  512, 128),
        ("cascade_b32_pre1024_suf256", 32, 32, 8, 128, 1024, 256),
        ("cascade_b64_pre2048_suf256", 64, 32, 8, 128, 2048, 256),
    ]
    for idx, (name, B, H_q, H_kv, D, S_pre, max_suf) in enumerate(cases):
        inp = make_inputs(B, H_q, H_kv, D, S_pre, max_suf, seed=200 + idx, dev=dev)
        y_r = ref_eager(*inp)
        y_o = paged_cascade_shared_prefix(*inp)
        torch.npu.synchronize()
        mx = (y_o.float() - y_r.float()).abs().max().item()
        t_op = bench_us(lambda: paged_cascade_shared_prefix(*inp))
        t_eg = bench_us(lambda: ref_eager(*inp), warmup=1, iters=4)
        roof = roofline_us(B, H_q, H_kv, D, S_pre, int(inp[6].sum().item()))
        print(f"[DEV] {name:28s} | max={mx:.2e} | op={t_op:8.1f}us eager={t_eg:9.1f}us | {t_eg/t_op:6.2f}x | HAP={min(100.0, roof/t_op*100.0):5.2f}%")
