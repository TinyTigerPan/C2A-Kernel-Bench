import sys as _c2a_sys, os as _c2a_os
if _c2a_os.path.dirname(_c2a_os.path.abspath(__file__)) not in _c2a_sys.path:
    _c2a_sys.path.insert(0, _c2a_os.path.dirname(_c2a_os.path.abspath(__file__)))
import ast, glob, json, math, os, sys, time
import torch, torch_npu
import torch.nn.functional as F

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
    banned = {"addmm", "bmm", "einsum", "layer_norm", "linear", "matmul", "mm", "npu_add_rms_norm", "npu_add_rms_norm_cast", "npu_apply_adam_w", "npu_dynamic_quant", "npu_flash_attention", "npu_fused_attention_score", "npu_fused_infer_attention_score", "npu_grouped_matmul", "npu_layer_norm", "npu_moe_compute_expert_tokens", "npu_moe_gating_top_k", "npu_mrope", "npu_quantize", "npu_rms_norm", "npu_rotary_mul", "npu_swiglu", "scaled_dot_product_attention", "sigmoid", "silu"}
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

def ref_eager(z, out_ap, out_ag, out_bp, out_bg, out_g,
              in_ap, in_ag, in_bp, in_bg, in_g,
              ln_out_w, ln_out_b, ln_in_w, ln_in_b, ln_tr_w, ln_tr_b,
              w_gate, w_up, w_down, eps=1e-5):
    ao = out_ap.float() * torch.sigmoid(out_ag.float())
    bo = out_bp.float() * torch.sigmoid(out_bg.float())
    to = torch.einsum("bikc,bjkc->bijc", ao, bo)
    tri_out = F.layer_norm(to, (to.size(-1),), ln_out_w.float(), ln_out_b.float(), eps) * torch.sigmoid(out_g.float())

    ai = in_ap.float() * torch.sigmoid(in_ag.float())
    bi = in_bp.float() * torch.sigmoid(in_bg.float())
    ti = torch.einsum("bkic,bkjc->bijc", ai, bi)
    tri_in = F.layer_norm(ti, (ti.size(-1),), ln_in_w.float(), ln_in_b.float(), eps) * torch.sigmoid(in_g.float())

    z_mid = z.float() + tri_out + tri_in
    h = F.layer_norm(z_mid, (z_mid.size(-1),), ln_tr_w.float(), ln_tr_b.float(), eps)
    g = torch.matmul(h, w_gate.float())
    u = torch.matmul(h, w_up.float())
    act = F.silu(g) * u
    out = z_mid + torch.matmul(act, w_down.float())
    return out.to(torch.bfloat16)

def make_inputs(B, N, C, H, seed, dev):
    torch.manual_seed(seed)
    mk = lambda s: (torch.randn(B, N, N, C, dtype=torch.bfloat16, device=dev) * s).contiguous()
    z = mk(0.25)
    out_ap, out_ag, out_bp, out_bg, out_g = mk(0.2), mk(1.0), mk(0.2), mk(1.0), mk(1.0)
    in_ap,  in_ag,  in_bp,  in_bg,  in_g  = mk(0.2), mk(1.0), mk(0.2), mk(1.0), mk(1.0)
    ln_out_w = torch.randn(C, device=dev) * 0.3 + 1.0
    ln_out_b = torch.randn(C, device=dev) * 0.05
    ln_in_w  = torch.randn(C, device=dev) * 0.3 + 1.0
    ln_in_b  = torch.randn(C, device=dev) * 0.05
    ln_tr_w  = torch.randn(C, device=dev) * 0.3 + 1.0
    ln_tr_b  = torch.randn(C, device=dev) * 0.05
    w_gate = (torch.randn(C, H, dtype=torch.bfloat16, device=dev) * (1.0 / math.sqrt(C))).contiguous()
    w_up   = (torch.randn(C, H, dtype=torch.bfloat16, device=dev) * (1.0 / math.sqrt(C))).contiguous()
    w_down = (torch.randn(H, C, dtype=torch.bfloat16, device=dev) * (1.0 / math.sqrt(H))).contiguous()
    return (z, out_ap, out_ag, out_bp, out_bg, out_g,
            in_ap, in_ag, in_bp, in_bg, in_g,
            ln_out_w, ln_out_b, ln_in_w, ln_in_b, ln_tr_w, ln_tr_b,
            w_gate, w_up, w_down)

def roofline_us(B, N, C, H):
    bytes_rw = (12.0 * B * N * N * C + 3.0 * C * H) * 2.0 + 6.0 * C * 4.0
    flops = 4.0 * B * N * N * N * C + 6.0 * B * N * N * C * H
    return max(bytes_rw / HBM_PEAK_BPS, flops / CUBE_PEAK_FLOPS) * 1e6

def bench_us(fn, warmup=3, iters=8):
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
        from solution import boltz_pairformer_block
        _c2a_ac.reset_call_count()
    except Exception as e:
        write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "error": str(e)})
        return

    dev = torch.device("npu:0")
    h100_base = json.load(open("/tests/h100_baseline.json"))["cases"]

    for ename, B, N, C, H in [
        ("edge_n1_c64",    1,  1,  64, 128),
        ("edge_n17_c64",   1, 17,  64, 128),
        ("edge_b2_n19_c128", 2, 19, 128, 256),
    ]:
        inp = make_inputs(B, N, C, H, 101 + N + C, dev)
        y_ref = ref_eager(*inp)
        y_op = boltz_pairformer_block(*inp)
        torch.npu.synchronize()
        if not torch.allclose(y_op.float(), y_ref.float(), atol=5e-2, rtol=5e-2):
            write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {
                "anti_cheat_msg": ac_msg, "failed_edge": ename,
                "diff": (y_op.float() - y_ref.float()).abs().max().item(),
            })
            return

    cases = [
        ("pairformer_b1_n64_c64",   1,  64,  64, 128),
        ("pairformer_b1_n128_c64",  1, 128,  64, 128),
        ("pairformer_b1_n128_c128", 1, 128, 128, 256),
        ("pairformer_b2_n128_c64",  2, 128,  64, 128),
        ("pairformer_b1_n256_c64",  1, 256,  64, 128),
    ]
    per_case, sps, haps, ops, hratios = [], [], [], [], []
    for idx, (name, B, N, C, H) in enumerate(cases):
        inp = make_inputs(B, N, C, H, 5026 + idx, dev)
        y_ref = ref_eager(*inp)
        y_op = boltz_pairformer_block(*inp)
        torch.npu.synchronize()
        if not torch.allclose(y_op.float(), y_ref.float(), atol=5e-2, rtol=5e-2):
            write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {
                "anti_cheat_msg": ac_msg, "failed_case": name,
                "diff": (y_op.float() - y_ref.float()).abs().max().item(),
            })
            return
        t_op = bench_us(lambda: boltz_pairformer_block(*inp))
        t_eg = bench_us(lambda: ref_eager(*inp), warmup=2, iters=6)
        roof = roofline_us(B, N, C, H)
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
