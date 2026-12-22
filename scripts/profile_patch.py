"""Operator profile of one forward pass at one patch size (CPU, torch profiler), for finding code-level waste.
python scripts/profile_patch.py [--patch 2] [--rows 2] [--t 4096] [--rowsort self_cpu_time_total]"""

from __future__ import annotations

import argparse

import numpy as np
import torch

from yhatmodels import ChakraTS

a = argparse.ArgumentParser()
a.add_argument("--patch", type=int, default=2)
a.add_argument("--rows", type=int, default=2)
a.add_argument("--t", type=int, default=4096)
a.add_argument("--threads", type=int, default=6)
args = a.parse_args()
torch.set_num_threads(args.threads)
net = ChakraTS.from_pretrained("ChakraTS-OS-10M", device="cpu").net.eval()
p, h = args.patch, 24
n_ctx = min(args.t, 32768 * p // 16) // p
width = (n_ctx + -(-h // p)) * p
rng = np.random.default_rng(0)
v = np.full((args.rows, width), np.nan, np.float32)
v[:, : n_ctx * p] = rng.normal(50, 10, (args.rows, n_ctx * p))
v = torch.tensor(v)
g, r = torch.arange(args.rows), torch.zeros(args.rows, dtype=torch.long)
with torch.no_grad():
    net(v, g, r, patch=p)
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU], record_shapes=False) as prof:
        for _ in range(3):
            net(v, g, r, patch=p)
print(f"patch {p}, {args.rows} rows x {width // p} tokens")
print(prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=16))
