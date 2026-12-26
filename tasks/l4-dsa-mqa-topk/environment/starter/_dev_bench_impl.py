import argparse, math, time, torch, torch_npu
import torch.nn.functional as F
from solution import dsa_fused_mqa_topk

H_IDX = 32
D_HEAD = 128
HBM_PEAK_BPS = 1.6e12
CUBE_PEAK_FLOPS = 313.0e12

def ref_scores_and_topk(q, k, scales, weights, starts, ends, topk):
    R = q.size(0)
    S = k.size(0)
    logits = torch.matmul(q.reshape(R * H_IDX, D_HEAD), k.t()).reshape(R, H_IDX, S).float()
    scores = (F.relu(logits) * weights.unsqueeze(-1)).sum(dim=1) * scales.unsqueeze(0)
    pos = torch.arange(S, device=q.device, dtype=torch.int32).unsqueeze(0)
    mask = (pos >= starts.unsqueeze(1)) & (pos < ends.unsqueeze(1))
    masked = scores.masked_fill(~mask, float("-inf"))
    k_eff = min(topk, S)
    vals, idx = torch.topk(masked, k_eff, dim=-1, largest=True, sorted=False)
    idx = idx.to(torch.int32)
    idx = torch.where(vals == float("-inf"), torch.full_like(idx, -1), idx)
    if k_eff < topk:
        pad = torch.full((R, topk - k_eff), -1, dtype=torch.int32, device=q.device)
        idx = torch.cat([idx, pad], dim=-1)
    return scores, idx

def check_topk_quality(got_idx, ref_scores, starts, ends, topk):
    R = int(ref_scores.shape[0])
    if not isinstance(got_idx, torch.Tensor):
        return False, f"expected torch.Tensor, got {type(got_idx).__name__}"
    if tuple(got_idx.shape) != (R, topk):
        return False, f"shape mismatch: got {tuple(got_idx.shape)}, expected {(R, topk)}"
    if got_idx.dtype != torch.int32:
        return False, f"dtype mismatch: got {got_idx.dtype}, expected torch.int32"
    if got_idx.device != ref_scores.device:
        return False, f"device mismatch: got {got_idx.device}, expected {ref_scores.device}"
    got_cpu = got_idx.cpu()
    sc_cpu = ref_scores.cpu()
    st_cpu = starts.cpu().tolist()
    en_cpu = ends.cpu().tolist()
    min_recall = 1.0
    min_ratio = 1.0
    max_boundary_viol = 0.0
    for r in range(R):
        s, e = st_cpu[r], en_cpu[r]
        n_vis = max(0, e - s)
        exp_valid = min(n_vis, topk)
        row_got = got_cpu[r].tolist()
        valid = [x for x in row_got if x != -1]
        if len(valid) != exp_valid:
            return False, f"row {r}: valid count {len(valid)} != {exp_valid}"
        if len(set(valid)) != len(valid):
            return False, f"row {r}: duplicate indices"
        if any(x < s or x >= e for x in valid):
            return False, f"row {r}: out-of-range index for [{s}, {e})"
        if exp_valid == 0:
            continue
        vis_scores = sc_cpu[r, s:e]
        if exp_valid == n_vis:
            continue
        ref_vals, ref_rel_idx = torch.topk(vis_scores, exp_valid, largest=True, sorted=True)
        ref_set = set((ref_rel_idx + s).tolist())
        recall = len(ref_set.intersection(valid)) / exp_valid
        min_recall = min(min_recall, recall)
        kth_val = ref_vals[-1].item()
        max_abs = max(vis_scores.abs().max().item(), 1.0)
        got_vals = sc_cpu[r, valid]
        viol = max(0.0, (kth_val - got_vals.min().item()) / max_abs)
        max_boundary_viol = max(max_boundary_viol, viol)
        ref_mean = ref_vals.mean().item()
        got_mean = got_vals.mean().item()
        if abs(ref_mean) > 1e-4:
            min_ratio = min(min_ratio, got_mean / ref_mean)
    ok = (min_recall >= 0.995) and (max_boundary_viol <= 1.0e-2) and (min_ratio >= 0.9995)
    return ok, f"recall={min_recall:.4f} ratio={min_ratio:.5f} bviol={max_boundary_viol:.2e}"

def roofline_us(rows, keys, starts, ends, topk):
    bytes_rw = (rows * H_IDX * D_HEAD + keys * D_HEAD) * 2 + (keys + rows * H_IDX + rows * 2 + rows * topk) * 4
    vis_sum = int((ends - starts).clamp(min=0).sum().item())
    flops = 2.0 * vis_sum * H_IDX * D_HEAD
    return max(bytes_rw / HBM_PEAK_BPS, flops / CUBE_PEAK_FLOPS) * 1e6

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
        ("prefill_r16_k8192_top2048",   16,  8192,  2048),
        ("prefill_r64_k16384_top2048",  64,  16384, 2048),
        ("prefill_r128_k16384_top2048", 128, 16384, 2048),
    ]
    if args.profile:
        R, S, K = 64, 16384, 2048
        q = torch.randn(R, H_IDX, D_HEAD, dtype=torch.bfloat16, device=dev) * 0.2
        k = torch.randn(S, D_HEAD, dtype=torch.bfloat16, device=dev) * 0.2
        scales = torch.rand(S, dtype=torch.float32, device=dev) + 0.5
        weights = torch.rand(R, H_IDX, dtype=torch.float32, device=dev) + 0.1
        starts = torch.zeros(R, dtype=torch.int32, device=dev)
        ends = torch.linspace(S // 2, S, R, dtype=torch.int32, device=dev)
        for _ in range(3):
            dsa_fused_mqa_topk(q, k, scales, weights, starts, ends, K)
        torch.npu.synchronize()
        return

    sps, haps = [], []
    for name, R, S, K in cases:
        torch.manual_seed(42 + R)
        q = torch.randn(R, H_IDX, D_HEAD, dtype=torch.bfloat16, device=dev) * 0.2
        k = torch.randn(S, D_HEAD, dtype=torch.bfloat16, device=dev) * 0.2
        scales = torch.rand(S, dtype=torch.float32, device=dev) + 0.5
        weights = torch.rand(R, H_IDX, dtype=torch.float32, device=dev) + 0.1
        starts = torch.zeros(R, dtype=torch.int32, device=dev)
        ends = torch.linspace(max(K + 512, S // 2), S, R, dtype=torch.int32, device=dev)

        ref_sc, _ = ref_scores_and_topk(q, k, scales, weights, starts, ends, K)
        got_idx = dsa_fused_mqa_topk(q, k, scales, weights, starts, ends, K)
        torch.npu.synchronize()
        ok, info = check_topk_quality(got_idx, ref_sc, starts, ends, K)

        t_op = bench_us(lambda: dsa_fused_mqa_topk(q, k, scales, weights, starts, ends, K), warmup=3, iters=10)
        t_eg = bench_us(lambda: ref_scores_and_topk(q, k, scales, weights, starts, ends, K), warmup=3, iters=10)
        roof = roofline_us(R, S, starts, ends, K)
        sp = t_eg / t_op
        hap = min(100.0, roof / t_op * 100.0)
        sps.append(sp); haps.append(hap)
        print(f"[DEV] {name:28s} | ok={ok} ({info}) | op={t_op:8.1f}us eager={t_eg:8.1f}us | {sp:6.2f}x | HAP={hap:5.2f}% (roof={roof:.1f}us)")
    print(f"[DEV] Geomean speedup={math.exp(sum(math.log(x) for x in sps)/len(sps)):.3f}x | Geomean HAP={math.exp(sum(math.log(max(x,1e-6)) for x in haps)/len(haps)):.2f}%")

if __name__ == "__main__":
    main()
