"""Speed of ChakraTS-OS-10M forecasts on this machine, per preset and workload, plus where the time goes (torch
profiler, top operators) for one workload. Also saves the forecasts so a later code change can be checked for
identical output (--check FILE).

  python scripts/bench_speed.py [--device cpu] [--threads 6] [--profile CASE] [--save out.npz] [--check ref.npz]"""

from __future__ import annotations

import argparse
import time

import numpy as np
import torch

from yhatmodels import ChakraTS

CASES = {  # name: (series, history length, horizon)
    "1x8760": (1, 8760, 24),  # a year of hourly prices, a day ahead
    "1x3000": (1, 3000, 24),  # a short history: every patch size reads it
    "16x8760": (16, 8760, 24),
    "16x30000": (16, 30000, 24),  # ~3.4 years hourly: the full 32,768 window at patch 16
    "1x4096": (1, 4096, 24),  # the longest history patch 2 reads: 2,048 tokens there
    "16x4096": (16, 4096, 24),
    "64x4096": (64, 4096, 24),
    "256x4096": (256, 4096, 24),
}


def data(n: int, t: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    x = np.arange(t)
    base = 50 + 20 * np.sin(2 * np.pi * x / 24) + 10 * np.sin(2 * np.pi * x / 168)
    return np.stack([base * (1 + 0.1 * i) + rng.normal(0, 5, t) for i in range(n)]).astype(np.float32)


def main() -> None:
    a = argparse.ArgumentParser()
    a.add_argument("--device", default="cpu")
    a.add_argument("--threads", type=int, default=6)
    a.add_argument("--cases", default=",".join(CASES))
    a.add_argument("--presets", default="fast,pro")
    a.add_argument("--profile", default="")
    a.add_argument("--save", default="")
    a.add_argument("--check", default="")
    args = a.parse_args()
    torch.set_num_threads(args.threads)
    model = ChakraTS.from_pretrained("ChakraTS-OS-10M", device=args.device)
    outs = {}
    for name in args.cases.split(","):
        n, t, h = CASES[name]
        y = data(n, t)
        for preset in args.presets.split(","):
            model.forecast(y[:1, -2000:], h=h, preset=preset)  # warm-up
            t0 = time.perf_counter()
            q = model.forecast(y, h=h, preset=preset, quantiles="all")
            dt = time.perf_counter() - t0
            outs[f"{name}_{preset}"] = np.asarray(q, np.float32)
            print(f"{name:9} {preset:4}: {dt:7.2f} s  ({dt / n:6.2f} s per series)", flush=True)
    if args.profile:
        n, t, h = CASES[args.profile]
        y = data(n, t)
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
            model.forecast(y, h=h, preset="pro")
        print(prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=18))
    if args.save:
        np.savez(args.save, **outs)
    if args.check:
        ref = np.load(args.check)
        for k, v in outs.items():
            d = np.abs(v - ref[k])
            rel = d.max() / max(1e-9, np.abs(ref[k]).max())
            print(f"check {k:16} max abs diff {d.max():.3g} (relative {rel:.2g})")


if __name__ == "__main__":
    main()
