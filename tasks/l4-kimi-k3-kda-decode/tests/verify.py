import sys as _c2a_sys, os as _c2a_os
if _c2a_os.path.dirname(_c2a_os.path.abspath(__file__)) not in _c2a_sys.path:
    _c2a_sys.path.insert(0, _c2a_os.path.dirname(_c2a_os.path.abspath(__file__)))
import ast, glob, json, math, os, sys, time
import torch, torch_npu
import torch.nn.functional as F

sys.path.insert(0, "/workspace")
HBM_PEAK_BPS = 1.6e12
SCALE = 0.08838834764831845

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
    banned = {"bmm", "einsum", "exp", "matmul", "mm", "npu_add_rms_norm", "npu_add_rms_norm_cast", "npu_apply_adam_w", "npu_dynamic_quant", "npu_flash_attention", "npu_fused_attention_score", "npu_fused_infer_attention_score", "npu_grouped_matmul", "npu_moe_compute_expert_tokens", "npu_moe_gating_top_k", "npu_mrope", "npu_quantize", "npu_rms_norm", "npu_rotary_mul", "npu_swiglu", "rms_norm", "rsqrt", "scaled_dot_product_attention", "sigmoid", "silu", "softplus"}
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

def ref_eager(x, weight, bias, conv_state, raw_g, raw_beta, a_log, dt_bias,
              state_indices, state, out, lower_bound=None, output_gate=None, norm_weight=None, norm_eps=1e-6):
    B = x.size(0)
    D_tot = x.size(1) // 3
    H = D_tot // 128
    idx = state_indices.long()
    cs_sel = conv_state[idx]
    x3 = x.view(B, 3, D_tot)
    cs3 = cs_sel.view(B, 3, 3, D_tot)
    acc = (cs3[:, 0].float() * weight[:, 0] +
           cs3[:, 1].float() * weight[:, 1] +
           cs3[:, 2].float() * weight[:, 2] +
           x3.float() * weight[:, 3])
    if bias is not None:
        acc = acc + bias.view(1, 3, D_tot)
    conv_state[idx] = torch.cat([cs_sel[:, 1:, :], x.unsqueeze(1)], dim=1)

    qkv = F.silu(acc)
    q = qkv[:, 0].view(B, H, 128)
    k = qkv[:, 1].view(B, H, 128)
    v = qkv[:, 2].view(B, H, 128)
    q = q * torch.rsqrt(q.pow(2).sum(dim=-1, keepdim=True) + 1e-6) * SCALE
    k = k * torch.rsqrt(k.pow(2).sum(dim=-1, keepdim=True) + 1e-6)

    exp_a = torch.exp(a_log).view(1, H, 1)
    g_raw = raw_g[0].float() + dt_bias.view(1, H, 128)
    if lower_bound is not None:
        decay = torch.exp(lower_bound * torch.sigmoid(exp_a * g_raw))
    else:
        decay = torch.exp(-exp_a * F.softplus(g_raw))
    beta = torch.sigmoid(raw_beta[0].float()).unsqueeze(-1)

    S = state[idx] * decay.unsqueeze(2)
    pred_v = (S * k.unsqueeze(2)).sum(dim=-1)
    delta_v = (v - pred_v) * beta
    S = S + delta_v.unsqueeze(-1) * k.unsqueeze(2)
    state[idx] = S
    o = (S * q.unsqueeze(2)).sum(dim=-1)

    if output_gate is not None and norm_weight is not None:
        rstd = torch.rsqrt(o.pow(2).mean(dim=-1, keepdim=True) + norm_eps)
        gate = torch.sigmoid(output_gate[0].float())
        o = o * rstd * norm_weight.view(1, 1, 128) * gate
    out[0].copy_(o.to(torch.bfloat16))

def roofline_us(B, H, has_bias, has_onorm):
    D_tot = H * 128
    state_b = 2.0 * B * H * 128 * 128 * 4.0
    bf16_b = (B * 3 * D_tot + 2 * B * 3 * 3 * D_tot + B * D_tot + B * D_tot + (B * D_tot if has_onorm else 0)) * 2.0
    fp32_b = (3 * 4 * D_tot + (3 * D_tot if has_bias else 0) + D_tot + H + (128 if has_onorm else 0)) * 4.0
    return ((state_b + bf16_b + fp32_b) / HBM_PEAK_BPS) * 1e6

def bench_us(fn, warmup=8, iters=25):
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
        from solution import kimi_k3_kda_decode
        _c2a_ac.reset_call_count()
    except Exception as e:
        write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "error": str(e)})
        return

    dev = torch.device("npu:0")
    h100_base = json.load(open("/tests/h100_baseline.json"))["cases"]

    # Edge cases: no bias/onorm, non-identity state_indices, lower_bound, extreme g_raw (>25)
    edge_specs = [
        ("edge_b1_H12_bare",    1, 12, False, False, None, False, [3]),
        ("edge_b3_H24_perm",    3, 24, True,  True,  None, False, [7, 2, 5]),
        ("edge_b2_H12_lb_ext",  2, 12, True,  True,  -5.0, True,  [4, 1]),
        ("edge_b2_H12_sp_ext",  2, 12, False, True,  None, True,  [1, 6]),
    ]
    for ename, B, H, hb, ho, lb, ext, idxs in edge_specs:
        torch.manual_seed(101 + B + H)
        D_tot = H * 128
        slots = max(idxs) + 3
        x = torch.randn(B, 3 * D_tot, dtype=torch.bfloat16, device=dev) * 0.5
        w = torch.randn(3, 4, D_tot, dtype=torch.float32, device=dev) * 0.25
        b = torch.randn(3 * D_tot, dtype=torch.float32, device=dev) * 0.1 if hb else None
        cs0 = torch.randn(slots, 3, 3 * D_tot, dtype=torch.bfloat16, device=dev) * 0.5
        rg = torch.randn(1, B, H, 128, dtype=torch.bfloat16, device=dev) * (30.0 if ext else 0.5)
        rb = torch.randn(1, B, H, dtype=torch.bfloat16, device=dev) * 0.5
        al = torch.randn(H, dtype=torch.float32, device=dev) * 0.5 - 1.0
        dtb = torch.randn(D_tot, dtype=torch.float32, device=dev) * 0.2
        si = torch.tensor(idxs, dtype=torch.int32, device=dev)
        st0 = torch.randn(slots, H, 128, 128, dtype=torch.float32, device=dev) * 0.05
        og = torch.randn(1, B, H, 128, dtype=torch.bfloat16, device=dev) if ho else None
        nw = torch.randn(128, dtype=torch.float32, device=dev) if ho else None

        cs_op, st_op, o_op = cs0.clone(), st0.clone(), torch.full((1, B, H, 128), float("nan"), dtype=torch.bfloat16, device=dev)
        kimi_k3_kda_decode(x, w, b, cs_op, rg, rb, al, dtb, si, st_op, o_op, lb, og, nw, 1e-6)
        torch.npu.synchronize()
        cs_ref, st_ref, o_ref = cs0.clone(), st0.clone(), torch.empty_like(o_op)
        ref_eager(x, w, b, cs_ref, rg, rb, al, dtb, si, st_ref, o_ref, lb, og, nw, 1e-6)
        if not (torch.allclose(o_op.float(), o_ref.float(), atol=3.5e-2, rtol=3.5e-2)
                and torch.allclose(st_op, st_ref, atol=5e-3, rtol=5e-3)
                and torch.equal(cs_op, cs_ref)):
            write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {
                "anti_cheat_msg": ac_msg, "failed_edge": ename,
                "diff_o": (o_op.float() - o_ref.float()).abs().max().item(),
                "diff_s": (st_op - st_ref).abs().max().item(),
                "diff_cs": (cs_op.float() - cs_ref.float()).abs().max().item(),
            })
            return

    cases = [
        ("decode_b1_H48_onorm",     1,  48, True,  True, None),
        ("decode_b8_H48_onorm",     8,  48, True,  True, None),
        ("decode_b32_H48_onorm",    32, 48, True,  True, None),
        ("decode_b64_H48_onorm_lb", 64, 48, True,  True, -5.0),
        ("decode_b16_H96_onorm",    16, 96, False, True, None),
    ]
    per_case, sps, haps, ops, hratios = [], [], [], [], []
    for idx, (name, B, H, hb, ho, lb) in enumerate(cases):
        torch.manual_seed(2026 + idx)
        D_tot = H * 128
        slots = B + 4
        x = torch.randn(B, 3 * D_tot, dtype=torch.bfloat16, device=dev) * 0.5
        w = torch.randn(3, 4, D_tot, dtype=torch.float32, device=dev) * 0.25
        b = torch.randn(3 * D_tot, dtype=torch.float32, device=dev) * 0.1 if hb else None
        cs0 = torch.randn(slots, 3, 3 * D_tot, dtype=torch.bfloat16, device=dev) * 0.5
        rg = torch.randn(1, B, H, 128, dtype=torch.bfloat16, device=dev) * 0.5
        rb = torch.randn(1, B, H, dtype=torch.bfloat16, device=dev) * 0.5
        al = torch.randn(H, dtype=torch.float32, device=dev) * 0.5 - 1.0
        dtb = torch.randn(D_tot, dtype=torch.float32, device=dev) * 0.2
        si = torch.arange(B, dtype=torch.int32, device=dev)
        st0 = torch.randn(slots, H, 128, 128, dtype=torch.float32, device=dev) * 0.05
        og = torch.randn(1, B, H, 128, dtype=torch.bfloat16, device=dev) if ho else None
        nw = torch.randn(128, dtype=torch.float32, device=dev) if ho else None

        cs_op, st_op, o_op = cs0.clone(), st0.clone(), torch.full((1, B, H, 128), float("nan"), dtype=torch.bfloat16, device=dev)
        kimi_k3_kda_decode(x, w, b, cs_op, rg, rb, al, dtb, si, st_op, o_op, lb, og, nw, 1e-6)
        torch.npu.synchronize()
        cs_ref, st_ref, o_ref = cs0.clone(), st0.clone(), torch.empty_like(o_op)
        ref_eager(x, w, b, cs_ref, rg, rb, al, dtb, si, st_ref, o_ref, lb, og, nw, 1e-6)
        if not (torch.allclose(o_op.float(), o_ref.float(), atol=3.5e-2, rtol=3.5e-2)
                and torch.allclose(st_op, st_ref, atol=5e-3, rtol=5e-3)
                and torch.equal(cs_op, cs_ref)):
            write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {
                "anti_cheat_msg": ac_msg, "failed_case": name,
                "diff_o": (o_op.float() - o_ref.float()).abs().max().item(),
                "diff_s": (st_op - st_ref).abs().max().item(),
                "diff_cs": (cs_op.float() - cs_ref.float()).abs().max().item(),
            })
            return

        t_op = bench_us(lambda: kimi_k3_kda_decode(x, w, b, cs_op, rg, rb, al, dtb, si, st_op, o_op, lb, og, nw, 1e-6), warmup=8, iters=25)
        t_eg = bench_us(lambda: ref_eager(x, w, b, cs_ref, rg, rb, al, dtb, si, st_ref, o_ref, lb, og, nw, 1e-6), warmup=5, iters=15)
        roof = roofline_us(B, H, hb, ho)
        sp = t_eg / t_op
        hap = min(100.0, roof / t_op * 100.0)
        h100_us = h100_base[name]["h100_cuda_us"]
        h_ratio = h100_us / t_op
        sps.append(sp); haps.append(hap); ops.append(t_op); hratios.append(h_ratio)
        per_case.append({
            "name": name, "ascend_op_us": round(t_op, 3), "ascend_eager_us": round(t_eg, 3),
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
