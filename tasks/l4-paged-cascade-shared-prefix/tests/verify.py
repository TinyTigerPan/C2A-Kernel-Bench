import sys as _c2a_sys, os as _c2a_os
if _c2a_os.path.dirname(_c2a_os.path.abspath(__file__)) not in _c2a_sys.path:
    _c2a_sys.path.insert(0, _c2a_os.path.dirname(_c2a_os.path.abspath(__file__)))
import ast, glob, json, math, os, sys, time
import torch, torch_npu

sys.path.insert(0, "/workspace")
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
    banned = {"bmm", "einsum", "exp", "logsumexp", "matmul", "mm", "npu_add_rms_norm", "npu_add_rms_norm_cast", "npu_apply_adam_w", "npu_dynamic_quant", "npu_flash_attention", "npu_fused_attention_score", "npu_fused_infer_attention_score", "npu_grouped_matmul", "npu_moe_compute_expert_tokens", "npu_moe_gating_top_k", "npu_mrope", "npu_quantize", "npu_rms_norm", "npu_rotary_mul", "npu_swiglu", "scaled_dot_product_attention", "softmax"}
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

def make_inputs(B, H_q, H_kv, D, S_pre, max_suf, page_size=16, seed=42, dev=None, custom_lens=None):
    g = torch.Generator(device="cpu").manual_seed(seed)
    q = (torch.randn(B, H_q, D, generator=g) * 0.5).to(torch.bfloat16).to(dev).contiguous()
    prefix_k = (torch.randn(S_pre, H_kv, D, generator=g) * 0.5).to(torch.bfloat16).to(dev).contiguous()
    prefix_v = (torch.randn(S_pre, H_kv, D, generator=g) * 0.5).to(torch.bfloat16).to(dev).contiguous()
    if custom_lens is not None:
        suffix_lens = torch.tensor(custom_lens, dtype=torch.int32)
        max_suf = max(max(custom_lens), 1)
    else:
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

def check_output(y_op, y_ref):
    if y_op.shape != y_ref.shape or y_op.dtype != torch.bfloat16:
        return False, f"shape/dtype mismatch: {y_op.shape} {y_op.dtype}"
    a, b = y_op.float(), y_ref.float()
    rel = ((a - b).norm() / b.norm().clamp_min(1e-8)).item()
    ok = torch.allclose(a, b, atol=1.5e-2, rtol=1.5e-2) and rel <= 5.0e-3
    if not ok:
        return False, f"max_abs={(a-b).abs().max().item():.3e} rel_l2={rel:.3e}"
    return True, f"rel_l2={rel:.2e}"

def roofline_us(B, H_q, H_kv, D, S_pre, sum_suf):
    bytes_rw = (2 * S_pre * H_kv * D + 2 * sum_suf * H_kv * D + 2 * B * H_q * D) * 2.0
    flops = 4.0 * H_q * D * (B * S_pre + sum_suf)
    return max(bytes_rw / HBM_PEAK_BPS, flops / CUBE_PEAK_FLOPS) * 1e6

def bench_us(fn, warmup=2, iters=8):
    for _ in range(warmup): fn()
    torch.npu.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters): fn()
    torch.npu.synchronize()
    return (time.perf_counter() - t0) / iters * 1e6

def main():
    ac_ok, ac_msg = check_anti_cheat()
    if not ac_ok:
        write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 0.0}, {"anti_cheat_msg": ac_msg})
        return
    try:
        import _c2a_anticheat as _c2a_ac
        _c2a_ac.install_runtime_hooks()
        from solution import paged_cascade_shared_prefix
        _c2a_ac.reset_call_count()
    except Exception as e:
        write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "error": str(e)})
        return

    dev = torch.device("npu:0")
    h100_base = json.load(open("/tests/h100_baseline.json"))["cases"]

    for ename, S_pre, lens in [
        ("edge_empty_prefix", 0, [19, 0, 33, 5]),
        ("edge_nonmul_prefix", 17, [0, 0, 1, 16]),
    ]:
        inp = make_inputs(4, 16, 4, 128, S_pre, 33, seed=710 + S_pre, dev=dev, custom_lens=lens)
        y_r = ref_eager(*inp)
        y_o = paged_cascade_shared_prefix(*inp)
        torch.npu.synchronize()
        ok, info = check_output(y_o, y_r)
        if not ok:
            write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "failed_edge": ename, "detail": info})
            return

    cases = [
        ("cascade_b16_pre512_suf128",  16, 32, 8, 128,  512, 128),
        ("cascade_b32_pre1024_suf256", 32, 32, 8, 128, 1024, 256),
        ("cascade_b64_pre2048_suf256", 64, 32, 8, 128, 2048, 256),
        ("cascade_b32_pre4096_suf512", 32, 32, 8, 128, 4096, 512),
        ("cascade_b64_pre4096_suf512", 64, 32, 8, 128, 4096, 512),
    ]
    per_case, sps, haps, ops, hratios = [], [], [], [], []
    for idx, (name, B, H_q, H_kv, D, S_pre, max_suf) in enumerate(cases):
        inp = make_inputs(B, H_q, H_kv, D, S_pre, max_suf, seed=200 + idx, dev=dev)
        y_r = ref_eager(*inp)
        y_o = paged_cascade_shared_prefix(*inp)
        torch.npu.synchronize()
        ok, info = check_output(y_o, y_r)
        if not ok:
            write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "failed_case": name, "detail": info})
            return
        iters_op = 6 if S_pre <= 2048 else 4
        iters_eg = 4 if S_pre <= 2048 else 2
        t_op = bench_us(lambda: paged_cascade_shared_prefix(*inp), warmup=2, iters=iters_op)
        t_eg = bench_us(lambda: ref_eager(*inp), warmup=1, iters=iters_eg)
        roof = roofline_us(B, H_q, H_kv, D, S_pre, int(inp[6].sum().item()))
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
    gm_sp, gm_hap, gm_op, gm_hr = round(gm(sps), 4), round(gm(haps), 2), round(gm(ops), 3), round(gm(hratios), 4)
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
