"""Time per patch size: how much of a "pro" forecast each size the model reads costs, for one history length and batch.
python scripts/bench_sizes.py [--device mps] [--n 16] [--t 4096] [--h 24]"""

from __future__ import annotations

import argparse
import time

import numpy as np
import torch

from yhatmodels import ChakraTS
from yhatmodels.ts.predictor import Series

a = argparse.ArgumentParser()
a.add_argument("--device", default="mps")
a.add_argument("--n", type=int, default=16)
a.add_argument("--t", type=int, default=4096)
a.add_argument("--h", type=int, default=24)
a.add_argument("--threads", type=int, default=6)
args = a.parse_args()
torch.set_num_threads(args.threads)
model = ChakraTS.from_pretrained("ChakraTS-OS-10M", device=args.device)
pred = model.predictor("pro")
rng = np.random.default_rng(0)
x = np.arange(args.t)
series = [Series((50 + 20 * np.sin(2 * np.pi * x / 24) + rng.normal(0, 5, args.t)).astype(np.float32)[None]) for _ in range(args.n)]


def sync():
    if args.device == "mps":
        torch.mps.synchronize()
    elif args.device.startswith("cuda"):
        torch.cuda.synchronize()


torch.set_grad_enabled(False)  # predict() runs under no_grad; _decode called directly here
total = 0.0
for size in pred.model.sizes:
    if size < pred.cfg.patch and args.t > pred._max_ctx(size):
        print(f"patch {size:2}: not read (history {args.t} > {pred._max_ctx(size)} steps)")
        continue
    pred.patch = size
    pred._decode(series[:1], args.h)  # warm-up
    sync()
    t0 = time.perf_counter()
    pred._decode(series, args.h)
    sync()
    dt = time.perf_counter() - t0
    pred.patch = None
    total += dt
    tokens = min(args.t, pred._max_ctx(size)) // size
    print(f"patch {size:2}: {dt:6.2f} s  ({tokens} context tokens)")
print(f"all sizes, one direction: {total:.2f} s (pro runs each twice: series and mirror)")
