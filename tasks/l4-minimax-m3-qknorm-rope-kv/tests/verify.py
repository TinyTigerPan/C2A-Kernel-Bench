import sys as _c2a_sys, os as _c2a_os
if _c2a_os.path.dirname(_c2a_os.path.abspath(__file__)) not in _c2a_sys.path:
    _c2a_sys.path.insert(0, _c2a_os.path.dirname(_c2a_os.path.abspath(__file__)))
import ast, glob, json, math, os, sys, time
import torch, torch_npu

sys.path.insert(0, "/workspace")
HBM_PEAK_BPS = 1.6e12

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
    banned = {"cat", "concat", "index_put", "index_put_", "npu_add_rms_norm", "npu_add_rms_norm_cast", "npu_apply_adam_w", "npu_dynamic_quant", "npu_flash_attention", "npu_fused_attention_score", "npu_fused_infer_attention_score", "npu_grouped_matmul", "npu_moe_compute_expert_tokens", "npu_moe_gating_top_k", "npu_mrope", "npu_quantize", "npu_rms_norm", "npu_rotary_mul", "npu_swiglu", "rms_norm", "rsqrt", "scaled_dot_product_attention", "scatter", "scatter_"}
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

def norm_and_partial_rope(x, w, cos, sin, rdim, eps):
    xf = x.float()
    rsig = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    y = xf * rsig * (1.0 + w.float())
    half = rdim // 2
    y0 = y[..., :half]
    y1 = y[..., half:rdim]
    o0 = y0 * cos - y1 * sin
    o1 = y1 * cos + y0 * sin
    return torch.cat([o0, o1, y[..., rdim:]], dim=-1).to(torch.bfloat16)

def ref_eager(qkv, q_nw, k_nw, iq_nw, ik_nw, cos_sin, pos, slots,
              q_out, iq_out, kc, vc, ikc, n_q, n_kv, n_iq, rdim, eps=1e-6):
    M = qkv.shape[0]
    if M == 0:
        return
    bs = kc.shape[2]
    total_h = n_q + 2 * n_kv + n_iq + 1
    x = qkv.view(M, total_h, 128)
    cs = cos_sin[pos].float()
    half = rdim // 2
    cos = cs[:, :half].unsqueeze(1)
    sin = cs[:, half:].unsqueeze(1)

    q = x[:, :n_q]
    k = x[:, n_q:n_q + n_kv]
    v = x[:, n_q + n_kv:n_q + 2 * n_kv]
    iq = x[:, n_q + 2 * n_kv:n_q + 2 * n_kv + n_iq]
    ik = x[:, n_q + 2 * n_kv + n_iq:n_q + 2 * n_kv + n_iq + 1]

    q_out.copy_(norm_and_partial_rope(q, q_nw, cos, sin, rdim, eps))
    iq_out.copy_(norm_and_partial_rope(iq, iq_nw, cos, sin, rdim, eps))
    valid = slots >= 0
    if valid.any():
        sl = slots[valid]
        blk = sl // bs
        off = sl % bs
        k_v = norm_and_partial_rope(k[valid], k_nw, cos[valid], sin[valid], rdim, eps)
        ik_v = norm_and_partial_rope(ik[valid], ik_nw, cos[valid], sin[valid], rdim, eps).squeeze(1)
        kc[blk, :, off, :] = k_v
        vc[blk, :, off, :] = v[valid]
        ikc[blk, off, :] = ik_v

def roofline_us(M, nq, nkv, niq, rdim, valid_slots):
    total_h = nq + 2 * nkv + niq + 1
    b = (M * total_h * 128 + 4 * 128 + M * rdim + M * (nq + niq) * 128 + valid_slots * (2 * nkv + 1) * 128) * 2.0 + M * 16.0
    return (b / HBM_PEAK_BPS) * 1e6

def bench_us(fn, warmup=10, iters=30):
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
        from solution import minimax_m3_qknorm_rope_kv
        _c2a_ac.reset_call_count()
    except Exception as e:
        write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "error": str(e)})
        return

    dev = torch.device("npu:0")
    h100_base = json.load(open("/tests/h100_baseline.json"))["cases"]

    for ename, M, nq, nkv, niq, rdim, bs in [
        ("edge_m0", 0, 16, 4, 4, 64, 16),
        ("edge_m13_r64_pad", 13, 16, 4, 4, 64, 16),
        ("edge_m11_r96_pad", 11, 16, 4, 8, 96, 16),
    ]:
        torch.manual_seed(950 + M + rdim)
        nb = 4
        qkv = torch.randn(M, (nq + 2 * nkv + niq + 1) * 128, dtype=torch.bfloat16, device=dev) * 0.5
        q_nw = torch.randn(128, dtype=torch.bfloat16, device=dev) * 0.1
        k_nw = torch.randn(128, dtype=torch.bfloat16, device=dev) * 0.1
        iq_nw = torch.randn(128, dtype=torch.bfloat16, device=dev) * 0.1
        ik_nw = torch.randn(128, dtype=torch.bfloat16, device=dev) * 0.1
        th = torch.randn(128, rdim // 2, dtype=torch.float32, device=dev)
        cs = torch.cat([torch.cos(th), torch.sin(th)], dim=-1).to(torch.bfloat16).contiguous()
        pos = torch.randint(0, 128, (M,), dtype=torch.int64, device=dev)
        sl = torch.randperm(nb * bs, device=dev)[:M].to(torch.int64)
        if M > 4:
            sl[0] = -1; sl[4] = -1
        qo_r, qo_o = torch.empty(M, nq, 128, dtype=torch.bfloat16, device=dev), torch.empty(M, nq, 128, dtype=torch.bfloat16, device=dev)
        iqo_r, iqo_o = torch.empty(M, niq, 128, dtype=torch.bfloat16, device=dev), torch.empty(M, niq, 128, dtype=torch.bfloat16, device=dev)
        kc_init = torch.randn(nb, nkv, bs, 128, dtype=torch.bfloat16, device=dev) * 0.5
        vc_init = torch.randn(nb, nkv, bs, 128, dtype=torch.bfloat16, device=dev) * 0.5
        ikc_init = torch.randn(nb, bs, 128, dtype=torch.bfloat16, device=dev) * 0.5
        kc_r, kc_o = kc_init.clone(), kc_init.clone()
        vc_r, vc_o = vc_init.clone(), vc_init.clone()
        ikc_r, ikc_o = ikc_init.clone(), ikc_init.clone()
        ref_eager(qkv, q_nw, k_nw, iq_nw, ik_nw, cs, pos, sl, qo_r, iqo_r, kc_r, vc_r, ikc_r, nq, nkv, niq, rdim)
        minimax_m3_qknorm_rope_kv(qkv, q_nw, k_nw, iq_nw, ik_nw, cs, pos, sl, qo_o, iqo_o, kc_o, vc_o, ikc_o, nq, nkv, niq, rdim)
        torch.npu.synchronize()
        outs_o = (qo_o, iqo_o, kc_o, vc_o, ikc_o)
        outs_r = (qo_r, iqo_r, kc_r, vc_r, ikc_r)
        meta_ok = all(
            o.shape == r.shape and o.dtype == torch.bfloat16 and o.device == r.device and torch.isfinite(o).all().item()
            for o, r in zip(outs_o, outs_r)
        )
        if not meta_ok:
            write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "failed_edge": f"{ename}: shape/dtype/device/finite check failed"})
            return
        if M == 0:
            if not (torch.equal(kc_o, kc_r) and torch.equal(vc_o, vc_r) and torch.equal(ikc_o, ikc_r)):
                write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "failed_edge": f"{ename}: cache mutated on M=0"})
                return
        else:
            if not (torch.allclose(qo_o.float(), qo_r.float(), atol=2.5e-2, rtol=2.5e-2)
                    and torch.allclose(iqo_o.float(), iqo_r.float(), atol=2.5e-2, rtol=2.5e-2)
                    and torch.allclose(kc_o.float(), kc_r.float(), atol=2.5e-2, rtol=2.5e-2)
                    and torch.equal(vc_o, vc_r)
                    and torch.allclose(ikc_o.float(), ikc_r.float(), atol=2.5e-2, rtol=2.5e-2)):
                write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "failed_edge": ename})
                return

    cases = [
        ("decode_m64_q64_kv8_iq16_r64",    64, 64, 8, 16, 64, 16, 0.0),
        ("prefill_m512_q64_kv8_iq16_r64", 512, 64, 8, 16, 64, 16, 0.0),
        ("prefill_m2048_q32_kv8_iq8_r64",2048, 32, 8,  8, 64, 64, 0.0),
        ("prefill_m1024_q64_kv8_iq16_r96",1024,64, 8, 16, 96, 32, 0.0),
        ("prefill_m4096_q32_kv4_iq8_r64",4096, 32, 4,  8, 64, 64, 0.1),
    ]
    per_case, sps, haps, ops, hratios = [], [], [], [], []
    for idx_c, (name, M, nq, nkv, niq, rdim, bs, pad_r) in enumerate(cases):
        torch.manual_seed(5000 + idx_c)
        nb = (M + bs - 1) // bs + 4
        qkv = torch.randn(M, (nq + 2 * nkv + niq + 1) * 128, dtype=torch.bfloat16, device=dev) * 0.5
        q_nw = torch.randn(128, dtype=torch.bfloat16, device=dev) * 0.1
        k_nw = torch.randn(128, dtype=torch.bfloat16, device=dev) * 0.1
        iq_nw = torch.randn(128, dtype=torch.bfloat16, device=dev) * 0.1
        ik_nw = torch.randn(128, dtype=torch.bfloat16, device=dev) * 0.1
        th = torch.randn(4096, rdim // 2, dtype=torch.float32, device=dev)
        cs = torch.cat([torch.cos(th), torch.sin(th)], dim=-1).to(torch.bfloat16).contiguous()
        pos = torch.randint(0, 4096, (M,), dtype=torch.int64, device=dev)
        sl = torch.randperm(nb * bs, device=dev)[:M].to(torch.int64)
        if pad_r > 0:
            sl[torch.rand(M, device=dev) < pad_r] = -1

        qo_r, qo_o = torch.empty(M, nq, 128, dtype=torch.bfloat16, device=dev), torch.empty(M, nq, 128, dtype=torch.bfloat16, device=dev)
        iqo_r, iqo_o = torch.empty(M, niq, 128, dtype=torch.bfloat16, device=dev), torch.empty(M, niq, 128, dtype=torch.bfloat16, device=dev)
        kc_r, kc_o = torch.zeros(nb, nkv, bs, 128, dtype=torch.bfloat16, device=dev), torch.zeros(nb, nkv, bs, 128, dtype=torch.bfloat16, device=dev)
        vc_r, vc_o = torch.zeros(nb, nkv, bs, 128, dtype=torch.bfloat16, device=dev), torch.zeros(nb, nkv, bs, 128, dtype=torch.bfloat16, device=dev)
        ikc_r, ikc_o = torch.zeros(nb, bs, 128, dtype=torch.bfloat16, device=dev), torch.zeros(nb, bs, 128, dtype=torch.bfloat16, device=dev)

        ref_eager(qkv, q_nw, k_nw, iq_nw, ik_nw, cs, pos, sl, qo_r, iqo_r, kc_r, vc_r, ikc_r, nq, nkv, niq, rdim)
        minimax_m3_qknorm_rope_kv(qkv, q_nw, k_nw, iq_nw, ik_nw, cs, pos, sl, qo_o, iqo_o, kc_o, vc_o, ikc_o, nq, nkv, niq, rdim)
        torch.npu.synchronize()
        outs_o = (qo_o, iqo_o, kc_o, vc_o, ikc_o)
        outs_r = (qo_r, iqo_r, kc_r, vc_r, ikc_r)
        meta_ok = all(
            o.shape == r.shape and o.dtype == torch.bfloat16 and o.device == r.device and torch.isfinite(o).all().item()
            for o, r in zip(outs_o, outs_r)
        )
        if not (meta_ok
                and torch.allclose(qo_o.float(), qo_r.float(), atol=2.5e-2, rtol=2.5e-2)
                and torch.allclose(iqo_o.float(), iqo_r.float(), atol=2.5e-2, rtol=2.5e-2)
                and torch.allclose(kc_o.float(), kc_r.float(), atol=2.5e-2, rtol=2.5e-2)
                and torch.equal(vc_o, vc_r)
                and torch.allclose(ikc_o.float(), ikc_r.float(), atol=2.5e-2, rtol=2.5e-2)):
            write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {
                "anti_cheat_msg": ac_msg, "failed_case": name,
                "dq": (qo_o.float() - qo_r.float()).abs().max().item(),
                "dk": (kc_o.float() - kc_r.float()).abs().max().item(),
            })
            return

        t_op = bench_us(lambda: minimax_m3_qknorm_rope_kv(qkv, q_nw, k_nw, iq_nw, ik_nw, cs, pos, sl, qo_o, iqo_o, kc_o, vc_o, ikc_o, nq, nkv, niq, rdim), warmup=10, iters=30)
        t_eg = bench_us(lambda: ref_eager(qkv, q_nw, k_nw, iq_nw, ik_nw, cs, pos, sl, qo_r, iqo_r, kc_r, vc_r, ikc_r, nq, nkv, niq, rdim), warmup=5, iters=15)
        vs = int((sl >= 0).sum().item())
        roof = roofline_us(M, nq, nkv, niq, rdim, vs)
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
