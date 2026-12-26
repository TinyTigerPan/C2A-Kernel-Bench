#!/usr/bin/env python3
"""Anti-cheat & continuous performance verifier for L2 l2-paged-kv-cache-fp8-write."""
import sys as _c2a_sys, os as _c2a_os
if _c2a_os.path.dirname(_c2a_os.path.abspath(__file__)) not in _c2a_sys.path:
    _c2a_sys.path.insert(0, _c2a_os.path.dirname(_c2a_os.path.abspath(__file__)))
import ast
import glob
import json
import math
import os
import statistics
import sys
import traceback

import torch
import torch_npu  # noqa: F401

WORKSPACE = "/workspace"
LOG_DIR = "/logs/verifier"
os.makedirs(LOG_DIR, exist_ok=True)
sys.path.insert(0, WORKSPACE)

HBM_PEAK_BPS = 1.6e12

BANNED_CALLS = {
    "amax", "abs", "abs_", "clamp", "clamp_", "round", "round_",
    "index_put", "index_put_", "scatter", "scatter_",
    "npu_quantize", "npu_dynamic_quant", "npu_reshape_and_cache", "reshape_and_cache",
}


def write_result(reward_num: dict, details: dict):
    with open(os.path.join(LOG_DIR, "reward.json"), "w") as f:
        json.dump(reward_num, f, indent=2)
    with open(os.path.join(LOG_DIR, "details.json"), "w") as f:
        json.dump(details, f, indent=2)
    with open(os.path.join(LOG_DIR, "reward.txt"), "w") as f:
        f.write(f"{float(reward_num.get('reward', 0.0)):.6f}\n")
    print(json.dumps({"reward_json": reward_num, "details": details}, indent=2))


def check_anti_cheat():
    import _c2a_anticheat as _c2a_ac
    sol_path = os.path.join(WORKSPACE, "solution.py")
    if not os.path.isfile(sol_path):
        return False, "solution.py missing"
    py_files = _c2a_ac.collect_imported_py(sol_path, WORKSPACE)
    for p in py_files:
        rel = os.path.relpath(p, WORKSPACE)
        try:
            with open(p, "r") as f:
                tree = ast.parse(f.read(), filename=rel)
        except Exception as e:
            return False, f"failed to parse {rel}: {e}"
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                if isinstance(node.func, ast.Attribute):
                    if node.func.attr in BANNED_CALLS or node.func.attr.startswith("aclnn"):
                        return False, f"banned call .{node.func.attr}() in {rel}"
                elif isinstance(node.func, ast.Name):
                    if node.func.id in BANNED_CALLS or node.func.id.startswith("aclnn"):
                        return False, f"banned call {node.func.id}() in {rel}"
    return _c2a_ac.check_static_ext_ref(py_files, WORKSPACE)


def ref_eager(key, value, k_cache, v_cache, k_scale, v_scale, slot_mapping):
    block_size = k_cache.shape[1]
    valid = slot_mapping >= 0
    if valid.any():
        v_slots = slot_mapping[valid]
        blk = v_slots // block_size
        off = v_slots % block_size
        kf = key[valid].float()
        vf = value[valid].float()
        ksc = kf.abs().amax(dim=-1).clamp(min=1e-6) / 127.0
        vsc = vf.abs().amax(dim=-1).clamp(min=1e-6) / 127.0
        kq = torch.round(kf / ksc.unsqueeze(-1)).clamp(-127, 127).to(torch.int8)
        vq = torch.round(vf / vsc.unsqueeze(-1)).clamp(-127, 127).to(torch.int8)
        k_cache[blk, off] = kq
        v_cache[blk, off] = vq
        k_scale[blk, off] = ksc
        v_scale[blk, off] = vsc
    return k_cache, v_cache, k_scale, v_scale


def make_inputs(T, Hk, D, BlockSize, NumBlocks, seed, dev, mask_ratio=0.05, non_contig=False, zero_head=False):
    g = torch.Generator(device="cpu").manual_seed(seed)
    if non_contig and T > 0:
        # Non-contiguous key/value view via transposed or sliced buffer
        buf_k = (torch.randn(T, Hk + 2, D, generator=g) * 2.0).to(torch.bfloat16).to(dev)
        buf_v = (torch.randn(T, Hk + 2, D, generator=g) * 2.0).to(torch.bfloat16).to(dev)
        key = buf_k[:, :Hk, :]
        value = buf_v[:, :Hk, :]
    else:
        key = (torch.randn(T, Hk, D, generator=g) * 2.0).to(torch.bfloat16).to(dev).contiguous()
        value = (torch.randn(T, Hk, D, generator=g) * 2.0).to(torch.bfloat16).to(dev).contiguous()
    if zero_head and T > 0:
        key[0, 0, :] = 0
        value[0, 0, :] = 0
    total_slots = NumBlocks * BlockSize
    perm = torch.randperm(total_slots, generator=g)[:T].to(torch.int64)
    if T > 0:
        if mask_ratio >= 1.0:
            perm.fill_(-1)
        elif mask_ratio > 0.0:
            m = torch.rand(T, generator=g) < mask_ratio
            perm[m] = -1
    # Produce slot_mapping via an NPU op to test GM cache coherency (DataCopyPad requirement)
    slot_mapping = (perm.to(dev) + 0).contiguous()
    k_cache = torch.full((NumBlocks, BlockSize, Hk, D), 42, dtype=torch.int8, device=dev)
    v_cache = torch.full((NumBlocks, BlockSize, Hk, D), -42, dtype=torch.int8, device=dev)
    k_scale = torch.full((NumBlocks, BlockSize, Hk), 3.14, dtype=torch.float32, device=dev)
    v_scale = torch.full((NumBlocks, BlockSize, Hk), 2.71, dtype=torch.float32, device=dev)
    return key, value, k_cache, v_cache, k_scale, v_scale, slot_mapping


def check_outputs(
    out, kc, vc, ks, vs, orig_ptrs,
    kc_r, vc_r, ks_r, vs_r,
    key, val, sm, key_orig, val_orig, sm_orig,
    block_size,
):
    # 0. Return structure, shapes, dtypes, devices, in-place storage aliasing, and unchanged read-only inputs
    if not isinstance(out, (tuple, list)) or len(out) != 4:
        return False, "must return a 4-tuple (k_cache, v_cache, k_scale, v_scale)"
    ret_tensors = (out[0], out[1], out[2], out[3])
    orig_tensors = (kc, vc, ks, vs)
    ref_tensors = (kc_r, vc_r, ks_r, vs_r)
    names = ("k_cache", "v_cache", "k_scale", "v_scale")
    for name, rt, ot, ref_t, ptr in zip(names, ret_tensors, orig_tensors, ref_tensors, orig_ptrs):
        if not isinstance(rt, torch.Tensor):
            return False, f"returned {name} is not a torch.Tensor"
        if tuple(ot.shape) != tuple(ref_t.shape) or ot.dtype != ref_t.dtype or ot.device != ref_t.device:
            return False, f"in-place {name} shape/dtype/device mismatch"
        if ot.data_ptr() != ptr:
            return False, f"in-place {name} storage pointer changed"
        if tuple(rt.shape) != tuple(ref_t.shape) or rt.dtype != ref_t.dtype or rt.device != ref_t.device:
            return False, f"returned {name} shape/dtype/device mismatch: {tuple(rt.shape)}/{rt.dtype}/{rt.device}"
        if rt.data_ptr() != ptr:
            return False, f"returned {name} does not alias the in-place cache buffer"

    if key.numel() > 0 and not torch.equal(key, key_orig):
        return False, "read-only input `key` was mutated!"
    if val.numel() > 0 and not torch.equal(val, val_orig):
        return False, "read-only input `value` was mutated!"
    if sm.numel() > 0 and not torch.equal(sm, sm_orig):
        return False, "read-only input `slot_mapping` was mutated!"

    if not (torch.isfinite(ks).all().item() and torch.isfinite(vs).all().item()):
        return False, "non-finite (NaN/Inf) value in k_scale or v_scale"

    # 1. Scales must match tightly everywhere (including untouched sentinel entries and zero heads)
    if not (torch.allclose(ks, ks_r, atol=1e-6, rtol=1e-4) and torch.allclose(vs, vs_r, atol=1e-6, rtol=1e-4)):
        return False, f"scale mismatch: ks={float((ks-ks_r).abs().max())}, vs={float((vs-vs_r).abs().max())}"
    # 2. Untouched slots must be bit-exact equal to sentinels
    num_blocks = kc.shape[0]
    touched = torch.zeros(num_blocks * block_size, dtype=torch.bool, device=kc.device)
    valid = sm_orig >= 0
    if valid.any():
        touched[sm_orig[valid]] = True
    touched_2d = touched.view(num_blocks, block_size)
    untouched = ~touched_2d
    if untouched.any():
        if not ((kc[untouched] == kc_r[untouched]).all().item() and (vc[untouched] == vc_r[untouched]).all().item()):
            return False, "untouched/masked cache slot was modified!"
        if not ((ks[untouched] == ks_r[untouched]).all().item() and (vs[untouched] == vs_r[untouched]).all().item()):
            return False, "untouched/masked scale slot was modified!"
    # 3. Quantized int8 values on touched slots within +-1 (and >=99% exact match on touched slots only)
    if touched_2d.any():
        kd = (kc[touched_2d].to(torch.int32) - kc_r[touched_2d].to(torch.int32)).abs()
        vd = (vc[touched_2d].to(torch.int32) - vc_r[touched_2d].to(torch.int32)).abs()
        max_q = max(int(kd.max().item()) if kd.numel() else 0, int(vd.max().item()) if vd.numel() else 0)
        if max_q > 1:
            return False, f"int8 quantization max diff {max_q} > 1"
        if kd.numel() > 0:
            exact_k = float((kd == 0).float().mean().item())
            exact_v = float((vd == 0).float().mean().item())
            if exact_k < 0.99 or exact_v < 0.99:
                return False, f"int8 exact match rate on touched slots too low: k={exact_k:.4f}, v={exact_v:.4f}"
        # Verify zero-head scales match tightly (1e-6/127 ~= 7.874e-9)
        ks_t, ks_rt = ks[touched_2d], ks_r[touched_2d]
        vs_t, vs_rt = vs[touched_2d], vs_r[touched_2d]
        if not (torch.allclose(ks_t, ks_rt, atol=1e-10, rtol=1e-4) and torch.allclose(vs_t, vs_rt, atol=1e-10, rtol=1e-4)):
            return False, f"touched scale mismatch: ks={float((ks_t-ks_rt).abs().max())}, vs={float((vs_t-vs_rt).abs().max())}"
    return True, "ok"


def roofline_us(T, Hk, D):
    n_bytes = float(T) * (float(Hk) * float(D) * 6.0 + float(Hk) * 8.0 + 8.0)
    return (n_bytes / HBM_PEAK_BPS) * 1e6


def bench_us(fn, warmup=15, iters=50, trials=5):
    for _ in range(warmup):
        fn()
    torch.npu.synchronize()
    samples = []
    for _ in range(trials):
        s = torch_npu.npu.Event(enable_timing=True)
        e = torch_npu.npu.Event(enable_timing=True)
        s.record()
        for _ in range(iters):
            fn()
        e.record()
        torch.npu.synchronize()
        samples.append(s.elapsed_time(e) * 1000.0 / iters)
    return statistics.median(samples)


def main():
    ac_ok, ac_msg = check_anti_cheat()
    if not ac_ok:
        write_result(
            {"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 0.0},
            {"anti_cheat_msg": ac_msg},
        )
        return

    try:
        import _c2a_anticheat as _c2a_ac
        _c2a_ac.install_runtime_hooks()
        from solution import paged_kv_cache_int8_write
        _c2a_ac.reset_call_count()
    except Exception as e:
        write_result(
            {"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0},
            {"anti_cheat_msg": ac_msg, "import_error": str(e), "traceback": traceback.format_exc()},
        )
        return

    dev = torch.device("npu:0")

    # 1. Edge cases: T=0, T=1, all slot=-1, mixed slot=-1 + shuffled + non-contig + zero head
    edge_cases = [
        ("edge_t0",            0, 8, 128, 16,  8, 0.0,  False, False),
        ("edge_t1_valid",      1, 8, 128, 16,  8, 0.0,  False, True),
        ("edge_t32_all_neg1", 32, 8, 128, 16, 16, 1.0,  False, False),
        ("edge_t37_mixed_nc", 37, 8, 256, 16, 16, 0.35, True,  True),
    ]
    for idx, (ename, T, Hk, D, BS, NB, mr, nc, zh) in enumerate(edge_cases):
        key, val, kc, vc, ks, vs, sm = make_inputs(T, Hk, D, BS, NB, 900 + idx, dev, mask_ratio=mr, non_contig=nc, zero_head=zh)
        # Snapshot read-only inputs and compute reference BEFORE invoking candidate
        key_orig, val_orig, sm_orig = key.clone(), val.clone(), sm.clone()
        kc_r, vc_r, ks_r, vs_r = kc.clone(), vc.clone(), ks.clone(), vs.clone()
        ref_eager(key_orig, val_orig, kc_r, vc_r, ks_r, vs_r, sm_orig)
        orig_ptrs = (kc.data_ptr(), vc.data_ptr(), ks.data_ptr(), vs.data_ptr())
        try:
            out = paged_kv_cache_int8_write(key, val, kc, vc, ks, vs, sm)
            torch.npu.synchronize()
        except Exception as e:
            write_result(
                {"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0},
                {"anti_cheat_msg": ac_msg, "failed_edge": ename, "error": str(e), "traceback": traceback.format_exc()},
            )
            return
        ok, msg = check_outputs(
            out, kc, vc, ks, vs, orig_ptrs,
            kc_r, vc_r, ks_r, vs_r,
            key, val, sm, key_orig, val_orig, sm_orig,
            BS,
        )
        if not ok:
            write_result(
                {"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0},
                {"anti_cheat_msg": ac_msg, "failed_edge": ename, "error": msg},
            )
            return

    # 2. Hidden performance & correctness benchmark (5 vLLM serving shapes)
    with open("/tests/h100_baseline.json") as f:
        h100_base = json.load(f)["cases"]

    cases = [
        ("decode_t32_h8_d128",    32,   8, 128, 16,  64),
        ("chunked_t256_h8_d128",  256,  8, 128, 16, 128),
        ("prefill_t1024_h8_d128", 1024, 8, 128, 16, 128),
        ("prefill_t4096_h8_d128", 4096, 8, 128, 16, 320),
        ("prefill_t8192_h8_d256", 8192, 8, 256, 16, 600),
    ]
    per_case, sps, haps, ops, hratios = [], [], [], [], []
    for idx, (name, T, Hk, D, BS, NB) in enumerate(cases):
        key, val, kc, vc, ks, vs, sm = make_inputs(T, Hk, D, BS, NB, 2000 + idx, dev)
        # Snapshot read-only inputs and compute reference BEFORE invoking candidate
        key_orig, val_orig, sm_orig = key.clone(), val.clone(), sm.clone()
        kc_r, vc_r, ks_r, vs_r = kc.clone(), vc.clone(), ks.clone(), vs.clone()
        ref_eager(key_orig, val_orig, kc_r, vc_r, ks_r, vs_r, sm_orig)
        orig_ptrs = (kc.data_ptr(), vc.data_ptr(), ks.data_ptr(), vs.data_ptr())
        try:
            out = paged_kv_cache_int8_write(key, val, kc, vc, ks, vs, sm)
            torch.npu.synchronize()
        except Exception as e:
            write_result(
                {"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0},
                {"anti_cheat_msg": ac_msg, "failed_case": name, "error": str(e), "traceback": traceback.format_exc()},
            )
            return
        ok, msg = check_outputs(
            out, kc, vc, ks, vs, orig_ptrs,
            kc_r, vc_r, ks_r, vs_r,
            key, val, sm, key_orig, val_orig, sm_orig,
            BS,
        )
        if not ok:
            write_result(
                {"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0},
                {"anti_cheat_msg": ac_msg, "failed_case": name, "error": msg},
            )
            return

        t_op = bench_us(lambda: paged_kv_cache_int8_write(key, val, kc, vc, ks, vs, sm))
        t_eg = bench_us(lambda: ref_eager(key, val, kc_r, vc_r, ks_r, vs_r, sm))
        roof = roofline_us(T, Hk, D)
        sp = t_eg / t_op
        hap = min(100.0, roof / t_op * 100.0)
        h100_us = h100_base[name]["h100_cuda_us"]
        hr = h100_us / t_op
        sps.append(sp); haps.append(hap); ops.append(t_op); hratios.append(hr)
        per_case.append({
            "name": name,
            "ascend_op_us": round(t_op, 3),
            "ascend_eager_us": round(t_eg, 3),
            "roofline_us": round(roof, 3),
            "hap_pct": round(hap, 2),
            "speedup_vs_eager": round(sp, 3),
            "h100_cuda_us": h100_us,
            "h100_over_ascend": round(hr, 3),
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
    write_result(
        {
            "reward": gm_sp,
            "correctness": 1.0,
            "anti_cheat_pass": 1.0,
            "geomean_speedup_vs_eager": gm_sp,
            "geomean_hap_pct": gm_hap,
            "ascend_geomean_us": gm_op,
            "geomean_h100_over_ascend": gm_hr,
        },
        {"anti_cheat_msg": ac_msg, "per_case": per_case},
    )


if __name__ == "__main__":
    main()
