"""Diagnostic: how many calls InstanSeg's TorchScript model needs before its time per call is stable.

Times N consecutive single-slice calls (as in benchmark.py's 2d and 3d-stitch modes) on the
bundled test file. Prints per-call times at selected points and writes them all to a CSV.

  pixi run python diagnose_instanseg_warmup.py --calls 300
"""

from __future__ import annotations

import argparse
import csv
import statistics
import time
from pathlib import Path

import numpy as np
import torch

from benchmark import DEFAULT_IMAGE, load_stack, read_xy_pixel_size


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--image", type=Path, default=DEFAULT_IMAGE)
    p.add_argument("--channel", type=int, default=0)
    p.add_argument("--calls", type=int, default=300)
    p.add_argument("--model", default="single_channel_nuclei")
    p.add_argument("--out", type=Path, default=Path("results/instanseg_warmup.csv"))
    args = p.parse_args()

    from instanseg import InstanSeg

    device = torch.device("cuda")
    stack = load_stack(args.image, args.channel)
    xy_um = read_xy_pixel_size(args.image)
    model = InstanSeg(args.model, device=str(device), verbosity=0)

    times = []
    for i in range(args.calls):
        sl = stack[i % len(stack)][None, None]  # (1, 1, Y, X): cycle through the slices
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        with torch.inference_mode():
            lab = model.eval_small_image(sl, pixel_size=xy_um, return_image_tensor=False, target="nuclei")
        lab.cpu()
        torch.cuda.synchronize(device)
        times.append(time.perf_counter() - t0)

    ms = np.array(times) * 1000
    print(f"{'call':>6} {'ms':>9}")
    for i in [*range(10), 14, 19, 29, 49, 74, 99, 149, 199, 249, 299, 399, 499]:
        if i < len(ms):
            print(f"{i + 1:>6} {ms[i]:>9.1f}")
    steady = statistics.median(ms[len(ms) // 2:])
    slow = np.nonzero(ms > 2 * steady)[0]
    print(f"\nsteady state (median of 2nd half): {steady:.1f} ms")
    print(f"calls slower than 2x steady: {len(slow)}; last one at call {slow[-1] + 1 if len(slow) else '-'}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["call", "ms"])
        w.writerows((i + 1, round(t, 3)) for i, t in enumerate(ms))
    print(f"all times written to {args.out}")


if __name__ == "__main__":
    main()
