import sys as _c2a_sys, os as _c2a_os
if _c2a_os.path.dirname(_c2a_os.path.abspath(__file__)) not in _c2a_sys.path:
    _c2a_sys.path.insert(0, _c2a_os.path.dirname(_c2a_os.path.abspath(__file__)))
import ast, glob, json, math, os, sys, time
import torch, torch_npu
import torch.nn.functional as F

sys.path.insert(0, "/workspace")
BLOCK = 16
TOPK = 8
HBM_PEAK_BPS = 1.6e12
CUBE_PEAK_FLOPS = 313.0e12

def write_result(reward_num: dict, details: dict):
    with open("/logs/verifier/reward.json", "w") as f:
        json.dump(reward_num, f, indent=2)
    with open("/logs/verifier/details.json", "w") as f:
        json.dump(details, f, indent=2)

def check_anti_cheat():
    import _c2a_anticheat as _c2a_ac
    sol_path = "/workspace/solution.py"
    if not os.path.exists(sol_path):
        return False, "solution.py missing"
    py_files = _c2a_ac.collect_imported_py(sol_path, "/workspace")
    banned = {"argsort", "bmm", "einsum", "matmul", "mm", "npu_add_rms_norm", "npu_add_rms_norm_cast", "npu_apply_adam_w", "npu_dynamic_quant", "npu_flash_attention", "npu_fused_attention_score", "npu_fused_infer_attention_score", "npu_grouped_matmul", "npu_moe_compute_expert_tokens", "npu_moe_gating_top_k", "npu_mrope", "npu_quantize", "npu_rms_norm", "npu_rotary_mul", "npu_swiglu", "scaled_dot_product_attention", "softmax", "sort", "topk"}
    for p in py_files:
        rel = os.path.relpath(p, "/workspace")
        try:
            with open(p, "r") as f:
                tree = ast.parse(f.read(), filename=rel)
        except Exception as e:
            return False, f"failed to parse {rel}: {e}"
        for node in ast.walk(tree):
            if isinstance(node, ast.MatMult):
                return False, f"banned @ operator in {rel}"
            if isinstance(node, ast.Call):
                if isinstance(node.func, ast.Attribute) and node.func.attr in banned:
                    return False, f"banned call .{node.func.attr}() in {rel}"
                if isinstance(node.func, ast.Name) and node.func.id in banned:
                    return False, f"banned call {node.func.id}() in {rel}"
    return _c2a_ac.check_static_ext_ref(py_files, "/workspace")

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

def check_output(y_op, y_ref):
    if y_op.shape != y_ref.shape or y_op.dtype != torch.bfloat16:
        return False, f"shape/dtype mismatch: {y_op.shape} {y_op.dtype}"
    a, b = y_op.float(), y_ref.float()
    rel_l2 = ((a - b).norm() / b.norm().clamp_min(1e-8)).item()
    ok_close = torch.allclose(a, b, atol=0.012, rtol=0.025)
    if not (ok_close and rel_l2 <= 0.008):
        return False, f"max_abs={(a-b).abs().max().item():.4e} rel_l2={rel_l2:.4e}"
    return True, f"rel_l2={rel_l2:.2e}"

def main():
    ac_ok, ac_msg = check_anti_cheat()
    if not ac_ok:
        write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 0.0}, {"anti_cheat_msg": ac_msg})
        return
    try:
        import _c2a_anticheat as _c2a_ac
        _c2a_ac.install_runtime_hooks()
        from solution import forward
        _c2a_ac.reset_call_count()
    except Exception as e:
        write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "error": str(e)})
        return

    dev = torch.device("npu:0")
    h100_base = json.load(open("/tests/h100_baseline.json"))["cases"]

    # Edge cases from original video_llsa verifier: irregular tail N=257, all-zero Q exact tie N=2305, short N=13
    for ename, B, H, N, zero_q in [
        ("edge_short_n13",       1, 2,   13, False),
        ("edge_tail_n257",       1, 2,  257, False),
        ("edge_zero_tie_n2305",  1, 2, 2305, True),
    ]:
        torch.manual_seed(900 + N)
        q = torch.randn(B, H, N, 128, dtype=torch.bfloat16, device=dev) * 0.5
        if zero_q:
            q.zero_()
        k = torch.randn(B, H, N, 128, dtype=torch.bfloat16, device=dev) * 0.5
        v = torch.randn(B, H, N, 128, dtype=torch.bfloat16, device=dev) * 0.5
        y_ref = ref_eager(q, k, v)
        y_op = forward(q, k, v)
        torch.npu.synchronize()
        ok, info = check_output(y_op, y_ref)
        if not ok:
            write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "failed_edge": ename, "detail": info})
            return

    # All 6 Wan2.1 video clip shapes (3 public + 3 hidden) with head permutation & V-sign anti-cheat
    cases = [
        ("wan_192x320_9f_n720",    1, 12,   720, 128),
        ("wan_256x448_17f_n2240",  1, 12,  2240, 128),
        ("wan_256x448_33f_n4032",  1, 12,  4032, 128),
        ("wan_320x512_25f_n4480",  1, 12,  4480, 128),
        ("wan_256x448_65f_n7616",  1, 12,  7616, 128),
        ("wan_384x640_49f_n12480", 1, 12, 12480, 128),
    ]
    per_case, sps, haps, ops, hratios = [], [], [], [], []
    for idx, (name, B, H, N, D) in enumerate(cases):
        q, k, v = make_video_qkv(B, H, N, D, 2026 + idx, dev)
        # Anti-cheat head permutation + V sign flip (matching video_llsa judge)
        perm = torch.randperm(H, generator=torch.Generator().manual_seed(700 + idx)).to(dev)
        signs = (torch.randint(0, 2, (1, H, 1, 1), generator=torch.Generator().manual_seed(800 + idx)).to(dev).to(torch.bfloat16) * 2 - 1)
        q_p = q[:, perm].contiguous()
        k_p = k[:, perm].contiguous()
        v_p = (v[:, perm] * signs).contiguous()

        y_ref = ref_eager(q_p, k_p, v_p)
        y_op = forward(q_p, k_p, v_p)
        torch.npu.synchronize()
        ok, info = check_output(y_op, y_ref)
        if not ok:
            write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "failed_case": name, "detail": info})
            return

        iters_op = 5 if N <= 4480 else 3
        iters_eg = 4 if N <= 4480 else 2
        t_op = bench_us(lambda: forward(q_p, k_p, v_p), warmup=1, iters=iters_op)
        t_eg = bench_us(lambda: ref_eager(q_p, k_p, v_p), warmup=1, iters=iters_eg)
        roof = roofline_us(B, H, N, D)
        sp = t_eg / t_op
        hap = min(100.0, roof / t_op * 100.0)
        h100_us = h100_base[name]["h100_cuda_us"]
        h_ratio = h100_us / t_op
        sps.append(sp); haps.append(hap); ops.append(t_op); hratios.append(h_ratio)
        per_case.append({
            "name": name, "accuracy": info, "ascend_op_us": round(t_op, 3), "ascend_eager_us": round(t_eg, 3),
            "roofline_us": round(roof, 3), "hap_pct": round(hap, 2),
            "speedup_vs_eager": round(sp, 3), "h100_cuda_us": h100_us, "h100_over_ascend": round(h_ratio, 3),
        })

    gm = lambda xs: math.exp(sum(math.log(max(x, 1e-9)) for x in xs) / len(xs))
    gm_sp = round(gm(sps), 4)
    gm_hap = round(gm(haps), 2)
    gm_op = round(gm(ops), 3)
    gm_hr = round(gm(hratios), 4)
    import _c2a_anticheat as _c2a_ac
    _rt_ok, _rt_msg = _c2a_ac.check_runtime_invoked()
    if not _rt_ok:
        write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 0.0}, {"anti_cheat_msg": _rt_msg})
        return
    write_result({
        "reward": gm_sp, "correctness": 1.0, "anti_cheat_pass": 1.0,
        "geomean_speedup_vs_eager": gm_sp, "geomean_hap_pct": gm_hap,
        "ascend_geomean_us": gm_op, "geomean_h100_over_ascend": gm_hr,
    }, {"anti_cheat_msg": ac_msg, "per_case": per_case})

if __name__ == "__main__":
    main()
