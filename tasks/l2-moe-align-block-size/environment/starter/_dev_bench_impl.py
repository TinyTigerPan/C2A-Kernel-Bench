import argparse, math, time, torch, torch_npu
from solution import moe_align_block_size

HBM_PEAK_BPS = 1.6e12

def ref_eager(topk_ids, num_experts, block_size, sorted_token_ids, expert_ids, num_tokens_post_pad):
    flat = topk_ids.view(-1)
    numel = flat.numel()
    dev = flat.device
    if numel == 0:
        num_tokens_post_pad.zero_()
        sorted_token_ids.fill_(0)
        expert_ids.fill_(-1)
        return
    valid = (flat >= 0) & (flat < num_experts)
    v_ids = flat[valid].long()
    v_idx = torch.arange(numel, device=dev, dtype=torch.int32)[valid]
    counts = torch.bincount(v_ids, minlength=num_experts).to(torch.int32)
    padded = ((counts + block_size - 1) // block_size) * block_size
    cumsum = torch.zeros(num_experts + 1, device=dev, dtype=torch.int32)
    cumsum[1:] = torch.cumsum(padded, dim=0)
    num_tokens_post_pad[0] = cumsum[num_experts]
    sorted_token_ids.fill_(numel)
    expert_ids.fill_(-1)
    blk_counts = (padded // block_size).long()
    active_e = torch.arange(num_experts, device=dev, dtype=torch.int32)
    exp_blocks = torch.repeat_interleave(active_e, blk_counts)
    if exp_blocks.numel() > 0:
        expert_ids[:exp_blocks.numel()] = exp_blocks
    if v_ids.numel() > 0:
        order = torch.argsort(v_ids, stable=True)
        s_e = v_ids[order]
        s_tok = v_idx[order]
        counts_cs = torch.zeros(num_experts + 1, device=dev, dtype=torch.long)
        counts_cs[1:] = torch.cumsum(counts.long(), dim=0)
        ranks = torch.arange(s_e.numel(), device=dev, dtype=torch.long) - counts_cs[s_e]
        sorted_token_ids[cumsum[s_e].long() + ranks] = s_tok

def check_exact(topk_ids, num_experts, block_size, s_op, e_op, n_op):
    flat = topk_ids.view(-1).cpu().tolist()
    numel = len(flat)
    buckets = [[] for _ in range(num_experts)]
    for i, e in enumerate(flat):
        if 0 <= e < num_experts:
            buckets[e].append(i)
    cs = [0]
    exp_blocks = []
    for e in range(num_experts):
        p = ((len(buckets[e]) + block_size - 1) // block_size) * block_size
        cs.append(cs[-1] + p)
        exp_blocks.extend([e] * (p // block_size))
    tot = cs[-1]
    if n_op.item() != tot:
        return False, f"total mismatch: {n_op.item()} vs {tot}"
    e_list = e_op.cpu().tolist()
    exp_full = exp_blocks + [-1] * (len(e_list) - len(exp_blocks))
    if e_list != exp_full:
        return False, "expert_ids mismatch"
    s_list = s_op.cpu().tolist()
    for e in range(num_experts):
        st, ed = cs[e], cs[e + 1]
        cnt = len(buckets[e])
        if sorted(s_list[st:st + cnt]) != buckets[e]:
            return False, f"bucket mismatch expert {e}"
        if any(v != numel for v in s_list[st + cnt:ed]):
            return False, f"padding mismatch expert {e}"
    if any(v != numel for v in s_list[tot:]):
        return False, "trailing sentinel mismatch"
    return True, "ok"

def roofline_us(numel, max_pad, max_blk):
    bytes_rw = (numel + max_pad + max_blk + 1) * 4.0
    return (bytes_rw / HBM_PEAK_BPS) * 1e6

def bench_us(fn, warmup=8, iters=25):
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
        ("decode_128_k8_E128_B64",   128,  8, 128, 64),
        ("prefill_1024_k8_E128_B64", 1024, 8, 128, 64),
        ("prefill_4096_k8_E256_B128", 4096, 8, 256, 128),
    ]
    if args.profile:
        M, K, E, B = 1024, 8, 128, 64
        tk = torch.randint(0, E, (M, K), dtype=torch.int32, device=dev)
        max_pad = ((M * K + E * (B - 1)) // B) * B
        s = torch.empty(max_pad, dtype=torch.int32, device=dev)
        e = torch.empty(max_pad // B, dtype=torch.int32, device=dev)
        n = torch.empty(1, dtype=torch.int32, device=dev)
        for _ in range(5):
            moe_align_block_size(tk, E, B, s, e, n)
        torch.npu.synchronize()
        return

    sps, haps = [], []
    for name, M, K, E, B in cases:
        torch.manual_seed(42)
        tk = torch.randint(0, E, (M, K), dtype=torch.int32, device=dev)
        max_pad = ((M * K + E * (B - 1)) // B) * B
        max_blk = max_pad // B
        s_op = torch.full((max_pad,), -7, dtype=torch.int32, device=dev)
        e_op = torch.full((max_blk,), -7, dtype=torch.int32, device=dev)
        n_op = torch.full((1,), -7, dtype=torch.int32, device=dev)
        moe_align_block_size(tk, E, B, s_op, e_op, n_op)
        torch.npu.synchronize()
        ok, msg = check_exact(tk, E, B, s_op, e_op, n_op)
        s_eg = torch.empty_like(s_op); e_eg = torch.empty_like(e_op); n_eg = torch.empty_like(n_op)
        t_op = bench_us(lambda: moe_align_block_size(tk, E, B, s_op, e_op, n_op))
        t_eg = bench_us(lambda: ref_eager(tk, E, B, s_eg, e_eg, n_eg), warmup=5, iters=15)
        roof = roofline_us(M * K, max_pad, max_blk)
        sp = t_eg / t_op
        hap = min(100.0, roof / t_op * 100.0)
        sps.append(sp); haps.append(hap)
        print(f"[DEV] {name:26s} | ok={ok} ({msg}) | op={t_op:8.2f}us eager={t_eg:8.2f}us | {sp:6.2f}x | HAP={hap:5.1f}% (roof={roof:.2f}us)")
    print(f"[DEV] Geomean speedup={math.exp(sum(math.log(x) for x in sps)/len(sps)):.3f}x | Geomean HAP={math.exp(sum(math.log(max(x,1e-6)) for x in haps)/len(haps)):.1f}%")

if __name__ == "__main__":
    main()
