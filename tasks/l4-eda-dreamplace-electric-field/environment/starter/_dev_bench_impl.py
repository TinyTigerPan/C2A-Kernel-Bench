import argparse, math, time, torch, torch_npu
from solution import dreamplace_electric_field

HBM_PEAK_BPS = 1.6e12
VEC_FP32_PEAK_FLOPS = 9.2e12

def make_eda_inputs(N_nets, N_cells, bx, by, seed, dev):
    g = torch.Generator(device="cpu").manual_seed(seed)
    W_die, H_die = 1000.0, 1000.0
    bin_w = W_die / bx
    bin_h = H_die / by
    degs = torch.randint(2, 7, (N_nets,), generator=g, dtype=torch.int32)
    degs[::64] = torch.randint(8, 25, ((N_nets + 63) // 64,), generator=g, dtype=torch.int32)
    degs[0] = 1
    net_ptr = torch.zeros(N_nets + 1, dtype=torch.int32)
    net_ptr[1:] = torch.cumsum(degs, dim=0)
    P = int(net_ptr[-1].item())
    net_cx = torch.rand((N_nets,), generator=g) * (W_die * 0.8) + W_die * 0.1
    net_cy = torch.rand((N_nets,), generator=g) * (H_die * 0.8) + H_die * 0.1
    net_id = torch.repeat_interleave(torch.arange(N_nets), degs.to(torch.long))
    pin_x = (net_cx[net_id] + (torch.rand((P,), generator=g) - 0.5) * 60.0).clamp(0.0, W_die)
    pin_y = (net_cy[net_id] + (torch.rand((P,), generator=g) - 0.5) * 60.0).clamp(0.0, H_die)
    net_weight = 0.5 + 1.5 * torch.rand((N_nets,), generator=g)
    gamma = 10.0
    cell_w = bin_w * (0.3 + 1.4 * torch.rand((N_cells,), generator=g))
    cell_h = bin_h * (0.3 + 1.4 * torch.rand((N_cells,), generator=g))
    cell_x = torch.rand((N_cells,), generator=g) * (W_die - cell_w)
    cell_y = torch.rand((N_cells,), generator=g) * (H_die - cell_h)
    return (
        pin_x.to(dev).contiguous(), pin_y.to(dev).contiguous(),
        net_ptr.to(dev).contiguous(), net_weight.to(dev).contiguous(), gamma,
        cell_x.to(dev).contiguous(), cell_y.to(dev).contiguous(),
        cell_w.to(dev).contiguous(), cell_h.to(dev).contiguous(),
        bin_w, bin_h, bx, by,
    )

def ref_eager(pin_x, pin_y, net_ptr, net_weight, gamma, cell_x, cell_y, cell_w, cell_h, bin_w, bin_h, num_bins_x, num_bins_y):
    dev = pin_x.device
    N_nets = net_weight.numel()
    deg = net_ptr[1:] - net_ptr[:-1]
    net_id = torch.repeat_interleave(torch.arange(N_nets, device=dev, dtype=torch.long), deg.to(torch.long))
    inv_g = 1.0 / gamma
    grads = []
    for coord in (pin_x, pin_y):
        c_max = torch.full((N_nets,), -1e30, device=dev, dtype=torch.float32)
        c_max.scatter_reduce_(0, net_id, coord, reduce="amax", include_self=True)
        c_min = torch.full((N_nets,), 1e30, device=dev, dtype=torch.float32)
        c_min.scatter_reduce_(0, net_id, coord, reduce="amin", include_self=True)
        ep = torch.exp((coord - c_max[net_id]) * inv_g)
        em = torch.exp((c_min[net_id] - coord) * inv_g)
        Sp = torch.zeros(N_nets, device=dev, dtype=torch.float32).index_add_(0, net_id, ep)
        Xp = torch.zeros(N_nets, device=dev, dtype=torch.float32).index_add_(0, net_id, coord * ep)
        Sm = torch.zeros(N_nets, device=dev, dtype=torch.float32).index_add_(0, net_id, em)
        Xm = torch.zeros(N_nets, device=dev, dtype=torch.float32).index_add_(0, net_id, coord * em)
        inv_Sp = (1.0 / Sp.clamp(min=1e-30))[net_id]
        inv_Sm = (1.0 / Sm.clamp(min=1e-30))[net_id]
        ap = (Xp / Sp.clamp(min=1e-30))[net_id]
        bm = (Xm / Sm.clamp(min=1e-30))[net_id]
        g = net_weight[net_id] * (
            (ep * inv_Sp) * (1.0 + (coord - ap) * inv_g)
            - (em * inv_Sm) * (1.0 - (coord - bm) * inv_g)
        )
        g = torch.where(deg[net_id] > 1, g, torch.zeros_like(g))
        grads.append(g)

    x0 = cell_x; x1 = cell_x + cell_w
    y0 = cell_y; y1 = cell_y + cell_h
    bx0 = torch.floor(x0 / bin_w).to(torch.long).clamp(0, num_bins_x - 1)
    by0 = torch.floor(y0 / bin_h).to(torch.long).clamp(0, num_bins_y - 1)
    max_sx = int(math.ceil(cell_w.max().item() / bin_w)) + 2 if cell_w.numel() > 0 else 0
    max_sy = int(math.ceil(cell_h.max().item() / bin_h)) + 2 if cell_h.numel() > 0 else 0
    dmap = torch.zeros(num_bins_y * num_bins_x, device=dev, dtype=torch.float32)
    for dy in range(max_sy):
        by = by0 + dy
        vy = by < num_bins_y
        by_c = by.clamp(max=num_bins_y - 1)
        oy = (torch.minimum(y1, (by_c + 1).to(torch.float32) * float(bin_h)) - torch.maximum(y0, by_c.to(torch.float32) * float(bin_h))).clamp(min=0.0) * vy.to(torch.float32)
        for dx in range(max_sx):
            bx = bx0 + dx
            vx = bx < num_bins_x
            bx_c = bx.clamp(max=num_bins_x - 1)
            ox = (torch.minimum(x1, (bx_c + 1).to(torch.float32) * float(bin_w)) - torch.maximum(x0, bx_c.to(torch.float32) * float(bin_w))).clamp(min=0.0) * vx.to(torch.float32)
            dmap.index_add_(0, by_c * num_bins_x + bx_c, ox * oy)
    return grads[0], grads[1], dmap.view(num_bins_y, num_bins_x)

def roofline_us(P, N_nets, N_cells, bx, by):
    bytes_rw = (4 * P + 2 * N_nets + 4 * N_cells + bx * by) * 4.0
    flops = P * 60.0 + N_cells * 32.0
    return max(bytes_rw / HBM_PEAK_BPS, flops / VEC_FP32_PEAK_FLOPS) * 1e6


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
        ("eda_n8k_c16k_b64",   8192,  16384,  64,  64),
        ("eda_n16k_c32k_b64", 16384,  32768,  64,  64),
        ("eda_n32k_c65k_b128",32768,  65536, 128, 128),
    ]
    if args.profile:
        inp = make_eda_inputs(32768, 65536, 128, 128, 42, dev)
        for _ in range(4): dreamplace_electric_field(*inp)
        torch.npu.synchronize()
        return
    for idx, (name, Nn, Nc, bx, by) in enumerate(cases):
        inp = make_eda_inputs(Nn, Nc, bx, by, 4046 + idx, dev)
        rgx, rgy, rdm = ref_eager(*inp)
        ogx, ogy, odm = dreamplace_electric_field(*inp)
        torch.npu.synchronize()
        ok = (
            tuple(ogx.shape) == tuple(rgx.shape) and tuple(ogy.shape) == tuple(rgy.shape) and tuple(odm.shape) == tuple(rdm.shape)
            and ogx.dtype == torch.float32 and ogy.dtype == torch.float32 and odm.dtype == torch.float32
            and torch.isfinite(ogx).all().item() and torch.isfinite(ogy).all().item() and torch.isfinite(odm).all().item()
            and torch.allclose(ogx, rgx, atol=1e-4, rtol=1e-4)
            and torch.allclose(ogy, rgy, atol=1e-4, rtol=1e-4)
            and torch.allclose(odm, rdm, atol=1e-4, rtol=1e-4)
        )
        egx = (ogx - rgx).abs().max().item()
        egy = (ogy - rgy).abs().max().item()
        edm = (odm - rdm).abs().max().item()
        t_op = bench_us(lambda: dreamplace_electric_field(*inp))
        t_eg = bench_us(lambda: ref_eager(*inp), warmup=3, iters=10)
        roof = roofline_us(inp[0].numel(), Nn, Nc, bx, by)
        print(f"{name:20s} ok={ok} err=({egx:.1e},{egy:.1e},{edm:.1e}) op={t_op:8.2f}us eager={t_eg:8.2f}us sp={t_eg/t_op:6.2f}x HAP={min(100.0, roof/t_op*100):5.2f}%")

if __name__ == "__main__":
    main()
