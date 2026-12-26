import sys as _c2a_sys, os as _c2a_os
if _c2a_os.path.dirname(_c2a_os.path.abspath(__file__)) not in _c2a_sys.path:
    _c2a_sys.path.insert(0, _c2a_os.path.dirname(_c2a_os.path.abspath(__file__)))
import ast, glob, json, math, os, sys, time
import torch, torch_npu

sys.path.insert(0, "/workspace")
HBM_PEAK_BPS = 1.6e12
VEC_FP32_PEAK_FLOPS = 9.2e12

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
    banned = {"bmm", "einsum", "matmul", "mm", "mv", "npu_add_rms_norm", "npu_add_rms_norm_cast", "npu_apply_adam_w", "npu_dynamic_quant", "npu_flash_attention", "npu_fused_attention_score", "npu_fused_infer_attention_score", "npu_grouped_matmul", "npu_moe_compute_expert_tokens", "npu_moe_gating_top_k", "npu_mrope", "npu_quantize", "npu_rms_norm", "npu_rotary_mul", "npu_swiglu", "scaled_dot_product_attention", "sum", "tensordot"}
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

def make_fmm_inputs(N_src, N_tgt, K_list, T_ops, seed, dev, all_empty=False):
    P = 16
    g = torch.Generator(device="cpu").manual_seed(seed)
    M_re = (torch.randn((N_src, P), generator=g) * 0.3).to(dev).contiguous()
    M_im = (torch.randn((N_src, P), generator=g) * 0.3).to(dev).contiguous()
    if all_empty:
        src = torch.full((N_tgt, K_list), -1, dtype=torch.int32, device=dev).contiguous()
    else:
        src = torch.randint(0, max(N_src, 1), (N_tgt, K_list), generator=g, dtype=torch.int32)
        drop = torch.rand((N_tgt, K_list), generator=g) < 0.12
        src = torch.where(drop, torch.tensor(-1, dtype=torch.int32), src).to(dev).contiguous()
    typ = torch.randint(0, T_ops, (N_tgt, K_list), generator=g, dtype=torch.int32).to(dev).contiguous()
    T_re = (torch.randn((T_ops, P, P), generator=g) * 0.15).to(dev).contiguous()
    T_im = (torch.randn((T_ops, P, P), generator=g) * 0.15).to(dev).contiguous()
    return M_re, M_im, src, typ, T_re, T_im

def ref_eager(M_re, M_im, interact_src, interact_type, T_re, T_im):
    N_tgt = interact_src.shape[0]
    P = M_re.shape[1]
    if N_tgt == 0:
        return (
            torch.empty((0, P), dtype=torch.float32, device=M_re.device),
            torch.empty((0, P), dtype=torch.float32, device=M_re.device),
        )
    valid = (interact_src >= 0).float().unsqueeze(-1)
    safe_s = interact_src.clamp(min=0).long()
    t = interact_type.long()
    mr = M_re[safe_s] * valid
    mi = M_im[safe_s] * valid
    tr = T_re[t]
    ti = T_im[t]
    l_re = torch.einsum("nkuv,nkv->nu", tr, mr) - torch.einsum("nkuv,nkv->nu", ti, mi)
    l_im = torch.einsum("nkuv,nkv->nu", tr, mi) + torch.einsum("nkuv,nkv->nu", ti, mr)
    return l_re, l_im

def roofline_us(N_src, N_tgt, K_list, T_ops, P=16):
    bytes_rw = ((N_src * P * 2) + (N_tgt * K_list * 2) + (T_ops * P * P * 2) + (N_tgt * P * 2)) * 4.0
    flops = N_tgt * K_list * (P * P * 8.0)
    return max(bytes_rw / HBM_PEAK_BPS, flops / VEC_FP32_PEAK_FLOPS) * 1e6

def bench_us(fn, warmup=5, iters=15):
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
        from solution import fmm_m2l_translation
        _c2a_ac.reset_call_count()
    except Exception as e:
        write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "error": str(e)})
        return

    dev = torch.device("npu:0")
    h100_base = json.load(open("/tests/h100_baseline.json"))["cases"]

    for ename, Ns, Nt, Kl, To, empty_flag in [
        ("edge_nt0", 16, 0, 32, 32, False),
        ("edge_all_neg1", 16, 4, 8, 32, True),
        ("edge_nt13_k7", 32, 13, 7, 32, False),
    ]:
        inps = make_fmm_inputs(Ns, Nt, Kl, To, 101 + Nt + Kl, dev, all_empty=empty_flag)
        lr_o, li_o = fmm_m2l_translation(*inps)
        torch.npu.synchronize()
        if Nt == 0:
            if tuple(lr_o.shape) != (0, 16) or tuple(li_o.shape) != (0, 16):
                write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "failed_edge": ename})
                return
        else:
            lr_r, li_r = ref_eager(*inps)
            if not (torch.allclose(lr_o, lr_r, atol=1e-4, rtol=1e-4) and torch.allclose(li_o, li_r, atol=1e-4, rtol=1e-4)):
                write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {
                    "anti_cheat_msg": ac_msg, "failed_edge": ename,
                    "d_re": (lr_o - lr_r).abs().max().item(),
                    "d_im": (li_o - li_r).abs().max().item(),
                })
                return

    cases = [
        ("fmm_m2l_n1k_k32",   1024,  1024, 32, 189),
        ("fmm_m2l_n2k_k32",   2048,  2048, 32, 189),
        ("fmm_m2l_n4k_k64",   4096,  4096, 64, 189),
        ("fmm_m2l_n8k_k64",   8192,  8192, 64, 189),
        ("fmm_m2l_n16k_k64", 16384, 16384, 64, 316),
    ]
    per_case, sps, haps, ops, hratios = [], [], [], [], []
    for idx, (name, Ns, Nt, Kl, To) in enumerate(cases):
        inps = make_fmm_inputs(Ns, Nt, Kl, To, 2426 + idx, dev)
        lr_r, li_r = ref_eager(*inps)
        lr_o, li_o = fmm_m2l_translation(*inps)
        torch.npu.synchronize()
        if not (torch.allclose(lr_o, lr_r, atol=1e-4, rtol=1e-4) and torch.allclose(li_o, li_r, atol=1e-4, rtol=1e-4)):
            write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {
                "anti_cheat_msg": ac_msg, "failed_case": name,
                "d_re": (lr_o - lr_r).abs().max().item(),
                "d_im": (li_o - li_r).abs().max().item(),
            })
            return
        t_op = bench_us(lambda: fmm_m2l_translation(*inps))
        t_eg = bench_us(lambda: ref_eager(*inps), warmup=3, iters=10)
        roof = roofline_us(Ns, Nt, Kl, To)
        sp = t_eg / t_op
        hap = min(100.0, roof / t_op * 100.0)
        h100_us = h100_base[name]["h100_cuda_us"]
        hr = h100_us / t_op
        sps.append(sp); haps.append(hap); ops.append(t_op); hratios.append(hr)
        per_case.append({
            "name": name, "ascend_op_us": round(t_op, 3), "ascend_eager_us": round(t_eg, 3),
            "roofline_us": round(roof, 3), "hap_pct": round(hap, 2),
            "speedup_vs_eager": round(sp, 3), "h100_cuda_us": h100_us, "h100_over_ascend": round(hr, 3),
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
