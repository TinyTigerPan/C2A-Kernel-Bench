import argparse, math, time
import torch, torch_npu
from solution import sgm_8dir_stereo_cost_dp

HBM_PEAK_BPS = 1.6e12
VEC_FP32_PEAK_FLOPS = 9.2e12

def ref_sgm(cost_vol, p1, p2):
    H, W, D = cost_vol.shape
    inf = 1e30

    def step_dp(c_cur, prev):
        m = prev.min(dim=-1, keepdim=True).values
        left = torch.empty_like(prev)
        left[..., 0] = inf
        left[..., 1:] = prev[..., :-1] + p1
        right = torch.empty_like(prev)
        right[..., -1] = inf
        right[..., :-1] = prev[..., 1:] + p1
        best = torch.minimum(torch.minimum(prev, left), torch.minimum(right, m + p2))
        return c_cur + best - m

    agg = torch.zeros_like(cost_vol)

    prev = cost_vol[:, 0, :]
    agg[:, 0, :] += prev
    for x in range(1, W):
        prev = step_dp(cost_vol[:, x, :], prev)
        agg[:, x, :] += prev

    prev = cost_vol[:, W - 1, :]
    agg[:, W - 1, :] += prev
    for x in range(W - 2, -1, -1):
        prev = step_dp(cost_vol[:, x, :], prev)
        agg[:, x, :] += prev

    prev = cost_vol[0, :, :]
    agg[0, :, :] += prev
    for y in range(1, H):
        prev = step_dp(cost_vol[y, :, :], prev)
        agg[y, :, :] += prev

    prev = cost_vol[H - 1, :, :]
    agg[H - 1, :, :] += prev
    for y in range(H - 2, -1, -1):
        prev = step_dp(cost_vol[y, :, :], prev)
        agg[y, :, :] += prev

    prev = cost_vol[0, :, :]
    agg[0, :, :] += prev
    for y in range(1, H):
        cur = cost_vol[y, :, :].clone()
        if W > 1:
            cur[1:, :] = step_dp(cost_vol[y, 1:, :], prev[:-1, :])
        agg[y, :, :] += cur
        prev = cur

    prev = cost_vol[H - 1, :, :]
    agg[H - 1, :, :] += prev
    for y in range(H - 2, -1, -1):
        cur = cost_vol[y, :, :].clone()
        if W > 1:
            cur[:-1, :] = step_dp(cost_vol[y, :-1, :], prev[1:, :])
        agg[y, :, :] += cur
        prev = cur

    prev = cost_vol[0, :, :]
    agg[0, :, :] += prev
    for y in range(1, H):
        cur = cost_vol[y, :, :].clone()
        if W > 1:
            cur[:-1, :] = step_dp(cost_vol[y, :-1, :], prev[1:, :])
        agg[y, :, :] += cur
        prev = cur

    prev = cost_vol[H - 1, :, :]
    agg[H - 1, :, :] += prev
    for y in range(H - 2, -1, -1):
        cur = cost_vol[y, :, :].clone()
        if W > 1:
            cur[1:, :] = step_dp(cost_vol[y, 1:, :], prev[:-1, :])
        agg[y, :, :] += cur
        prev = cur

    return agg

def roofline_us(H, W, D):
    # Minimum theoretical HBM traffic: read cost_vol once + write agg_cost once (or 8-dir fused), compute = 8 * H * W * D * 9 ops
    bytes_rw = 2 * H * W * D * 4
    flops = 8.0 * H * W * D * 9.0
    return max(bytes_rw / HBM_PEAK_BPS, flops / VEC_FP32_PEAK_FLOPS) * 1e6

def bench_us(fn, warmup=2, iters=6):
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
        ("stereo_128x160_d64", 128, 160, 64, 10.0, 120.0),
        ("stereo_240x320_d64", 240, 320, 64, 10.0, 120.0),
        ("stereo_256x512_d64", 256, 512, 64, 10.0, 120.0),
    ]
    if args.profile:
        torch.manual_seed(704)
        cv = (torch.rand((240, 320, 64), dtype=torch.float32, device=dev) * 64.0).contiguous()
        for _ in range(3):
            sgm_8dir_stereo_cost_dp(cv, 10.0, 120.0)
        torch.npu.synchronize()
        return
    sps, haps = [], []
    for name, H, W, D, p1, p2 in cases:
        torch.manual_seed(400 + H + D)
        cv = (torch.rand((H, W, D), dtype=torch.float32, device=dev) * 64.0).contiguous()
        ref = ref_sgm(cv, p1, p2)
        got = sgm_8dir_stereo_cost_dp(cv, p1, p2)
        torch.npu.synchronize()
        max_err = (got - ref).abs().max().item()
        ok = max_err < 1e-3
        t_op = bench_us(lambda: sgm_8dir_stereo_cost_dp(cv, p1, p2), warmup=3, iters=10)
        t_eg = bench_us(lambda: ref_sgm(cv, p1, p2), warmup=1, iters=3)
        roof = roofline_us(H, W, D)
        sp = t_eg / t_op
        hap = min(100.0, roof / t_op * 100.0)
        sps.append(sp); haps.append(hap)
        print(f"[DEV] {name:24s} | ok={ok} (err={max_err:.2e}) | op={t_op:8.1f}us eager={t_eg:10.1f}us | {sp:6.2f}x | HAP={hap:5.2f}% (roof={roof:.1f}us)")
    print(f"[DEV] Geomean speedup={math.exp(sum(math.log(x) for x in sps)/len(sps)):.3f}x | Geomean HAP={math.exp(sum(math.log(max(x,1e-6)) for x in haps)/len(haps)):.2f}%")

if __name__ == "__main__":
    main()
