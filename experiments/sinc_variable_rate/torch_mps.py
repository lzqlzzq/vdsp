#!/usr/bin/env python3
"""PyTorch MPS reference for the grid-driven sinc resampler.

Implements the user's select-add formulation of

    y[o] = sum_t kaiser(t) * sinc(t - h - dev[o]) * x[idx[o] - h + t]

with the per-output normalization sum_t kaiser(t)*sinc(...), on MPS (float32)
or CPU.  Two variants:

  select : loop over taps, y += w_t * x[idx - h + t]   (the select-add form)
  window : materialize x[idx[:,None] + k[None,:]] and reduce

Run:
    /tmp/sinc_torch/bin/python experiments/sinc_variable_rate/torch_mps.py --device mps
"""
import argparse
import math
import time

import torch


def make_kaiser(taps, device, dtype):
    beta = min(max(0.15 * taps - 0.5, 3.0), 14.5)
    t = torch.arange(taps, dtype=torch.float64)
    r = 2.0 * t / (taps - 1) - 1.0
    num = torch.i0(torch.tensor(beta, dtype=torch.float64) * torch.sqrt(1.0 - r * r))
    den = torch.i0(torch.tensor(beta, dtype=torch.float64))
    return (num / den).to(device=device, dtype=dtype)


def sinc(u):
    # torch.sinc is sin(pi u)/(pi u) with sinc(0)=1; fall back if MPS lacks it.
    try:
        return torch.sinc(u)
    except Exception:
        pi_u = math.pi * u
        return torch.where(u == 0.0, torch.ones_like(u), torch.sin(pi_u) / pi_u)


@torch.no_grad()
def resample_select(x, grid, h):
    taps = 2 * h + 1
    idx = torch.round(grid).to(torch.int64)
    dev = grid - idx.to(grid.dtype)
    k = torch.arange(-h, h + 1, device=grid.device, dtype=grid.dtype)
    kw = make_kaiser(taps, grid.device, grid.dtype)
    y = torch.zeros(grid.shape[0], device=grid.device, dtype=x.dtype)
    den = torch.zeros(grid.shape[0], device=grid.device, dtype=grid.dtype)
    for t in range(taps):
        w = kw[t] * sinc(k[t] - dev)
        y += w.to(x.dtype) * x[idx + k[t].to(torch.int64)]
        den += w
    return y / den.to(x.dtype)


@torch.no_grad()
def resample_window(x, grid, h):
    taps = 2 * h + 1
    idx = torch.round(grid).to(torch.int64)
    dev = grid - idx.to(grid.dtype)
    k = torch.arange(-h, h + 1, device=grid.device, dtype=grid.dtype)
    kw = make_kaiser(taps, grid.device, grid.dtype)
    win = x[idx[:, None] + k.to(torch.int64)[None, :]]
    w = kw[None, :] * sinc(k[None, :] - dev[:, None])
    return (win * w.to(x.dtype)).sum(1) / w.sum(1).to(x.dtype)


def bench(name, fn, x, grid, h, device, reps=10):
    fn(x, grid, h)
    sync(device)
    best = 1e9
    for _ in range(reps):
        if device == "mps":
            torch.mps.synchronize()
        t0 = time.perf_counter()
        y = fn(x, grid, h)
        if device == "mps":
            torch.mps.synchronize()
        best = min(best, time.perf_counter() - t0)
    print(f"  {name:8s} {best * 1e3:8.2f} ms")


def sync(device):
    if device == "mps":
        torch.mps.synchronize()


def run_case(device, h, m, reps):
    taps = 2 * h + 1
    n = int(m * 0.93) + 2 * taps + 64
    g = torch.Generator().manual_seed(3)
    x = torch.randn(n, generator=g).to(device)
    o = torch.arange(m, dtype=torch.float64)
    grid = (h + taps + o * 0.93 + 20.0 * torch.sin(o / 97.0)).to(device=device, dtype=torch.float32)
    print(f"taps={taps:3d} M={m:6d} n={n:6d}")
    for name, fn in (("select", resample_select), ("window", resample_window)):
        bench(name, fn, x, grid, h, device, reps)
    print()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", choices=["mps", "cpu"], default="mps")
    ap.add_argument("--reps", type=int, default=10)
    args = ap.parse_args()
    print("torch", torch.__version__, "mps available", torch.backends.mps.is_available())
    # Same cases as benchmark/sinc_variable_rate/bench.cpp.
    for h, m in ((31, 48000), (127, 48000), (255, 48000), (255, 4000)):
        run_case(args.device, h, m, args.reps if m != 4000 else max(3, args.reps // 2))


if __name__ == "__main__":
    main()
