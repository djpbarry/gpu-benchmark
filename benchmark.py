"""Benchmark Cellpose and InstanSeg nuclear segmentation in 2D and 3D.

Cases (model / mode):
  cellpose  / 2d         single Z slice
  cellpose  / 3d         native 3D (do_3D=True: XY, XZ, YZ flows combined)
  cellpose  / 3d-stitch  slice-by-slice 2D, then labels stitched across Z by IoU
  instanseg / 2d         single Z slice
  instanseg / 3d-stitch  slice-by-slice 2D (slices batched), then stitched across Z
InstanSeg has no native 3D model, so it is only benchmarked with "3d-stitch".

Example:
  pixi run python benchmark.py --repeats 3 --z-step 1.0
"""

from __future__ import annotations

import argparse
import csv
import platform
import statistics
import time
import traceback
import warnings
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable

import numpy as np
import tifffile
import torch
from bioio import BioImage

DEFAULT_IMAGE = Path("test_data/18.06.10_Experiment.lif_7.ome.tiff")


# --------------------------------------------------------------------------- I/O


def load_stack(path: Path, channel: int) -> np.ndarray:
    """Return the chosen channel as a (Z, Y, X) array."""
    img = BioImage(path)
    return np.asarray(img.get_image_data("ZYX", T=0, C=channel))


def read_xy_pixel_size(path: Path) -> float | None:
    """XY pixel size in microns from the TIFF resolution tags.

    The test file is an ImageJ hyperstack, so bioio cannot parse its pixel size.
    """
    with tifffile.TiffFile(path) as tif:
        tags = tif.pages[0].tags
        if "XResolution" not in tags:
            return None
        num, den = tags["XResolution"].value
        if num == 0:
            return None
        unit = tags["ResolutionUnit"].value if "ResolutionUnit" in tags else 1
        per_unit = den / num  # size of one pixel in the resolution unit
        if unit == 3:  # centimetre
            return per_unit * 1e4
        if unit == 2:  # inch
            return per_unit * 25400
        return None


# ----------------------------------------------------------------------- timing


def sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@dataclass
class Result:
    model: str
    mode: str
    input_shape: tuple
    load_s: float
    times_s: list[float] = field(default_factory=list)
    peak_mem_mb: float = float("nan")
    n_objects: int = 0
    error: str = ""

    def row(self) -> dict:
        t = self.times_s
        return {
            "model": self.model,
            "mode": self.mode,
            "input_shape": "x".join(map(str, self.input_shape)),
            "model_load_s": round(self.load_s, 3),
            "repeats": len(t),
            "mean_s": round(statistics.mean(t), 3) if t else "",
            "median_s": round(statistics.median(t), 3) if t else "",
            "std_s": round(statistics.stdev(t), 3) if len(t) > 1 else "",
            "min_s": round(min(t), 3) if t else "",
            "peak_gpu_mem_mb": round(self.peak_mem_mb, 1),
            "n_objects": self.n_objects,
            "error": self.error,
        }


def run_case(
    result: Result,
    fn: Callable[[], np.ndarray],
    device: torch.device,
    warmup: int,
    repeats: int,
) -> np.ndarray | None:
    """Run fn warmup + repeats times, timing each repeat. Returns the last labels."""
    labels = None
    try:
        for _ in range(warmup):
            fn()
            sync(device)
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
        for i in range(repeats):
            sync(device)
            t0 = time.perf_counter()
            labels = fn()
            sync(device)
            dt = time.perf_counter() - t0
            result.times_s.append(dt)
            print(f"    repeat {i + 1}/{repeats}: {dt:.3f} s")
        if device.type == "cuda":
            result.peak_mem_mb = torch.cuda.max_memory_allocated(device) / 2**20
        result.n_objects = int(len(np.unique(labels)) - 1)
    except Exception as e:  # keep going so one OOM doesn't kill the whole run
        result.error = f"{type(e).__name__}: {e}".splitlines()[0][:300]
        print(f"    FAILED: {result.error}")
        traceback.print_exc()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return labels


# ----------------------------------------------------------------------- models


def cellpose_cases(args, stack, plane, device, anisotropy):
    from cellpose import models

    # bfloat16 needs Ampere (sm_80) or newer; on older GPUs it is emulated and very slow.
    if args.cellpose_bf16 == "auto":
        use_bf16 = device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8
    else:
        use_bf16 = args.cellpose_bf16 == "on"

    t0 = time.perf_counter()
    model = models.CellposeModel(gpu=device.type == "cuda", device=device, use_bfloat16=use_bf16)
    sync(device)
    load_s = time.perf_counter() - t0
    print(f"  Cellpose model loaded in {load_s:.2f} s (bfloat16={use_bf16})")

    common = dict(batch_size=args.cellpose_batch, normalize=True)
    cases = {
        "2d": (plane.shape, lambda: model.eval(plane, **common)[0]),
        "3d": (
            stack.shape,
            lambda: model.eval(stack, z_axis=0, do_3D=True, anisotropy=anisotropy, **common)[0],
        ),
        "3d-stitch": (
            stack.shape,
            lambda: model.eval(
                stack, z_axis=0, do_3D=False, stitch_threshold=args.stitch_threshold, **common
            )[0],
        ),
    }
    return load_s, cases


def instanseg_cases(args, stack, plane, device, xy_um):
    from cellpose.utils import stitch3D
    from instanseg import InstanSeg

    t0 = time.perf_counter()
    model = InstanSeg(args.instanseg_model, device=str(device), verbosity=0)
    sync(device)
    load_s = time.perf_counter() - t0
    print(f"  InstanSeg '{args.instanseg_model}' loaded in {load_s:.2f} s")

    def segment(batch: np.ndarray) -> np.ndarray:
        """batch: (B, Y, X) -> labels (B, Y, X), each slice labelled independently."""
        out = []
        for i in range(0, len(batch), args.instanseg_batch):
            chunk = batch[i : i + args.instanseg_batch, None]  # (b, 1, Y, X)
            with torch.inference_mode():
                lab = model.eval_small_image(
                    chunk, pixel_size=xy_um, return_image_tensor=False, target="nuclei"
                )
            out.append(lab[:, 0].cpu().numpy().astype(np.int32))
        return np.concatenate(out)

    cases = {
        "2d": (plane.shape, lambda: segment(plane[None])[0]),
        "3d-stitch": (
            stack.shape,
            lambda: stitch3D(segment(stack), stitch_threshold=args.stitch_threshold),
        ),
    }
    return load_s, cases


# ------------------------------------------------------------------------- main


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--image", type=Path, default=DEFAULT_IMAGE)
    p.add_argument("--channel", type=int, default=0, help="nuclear channel index (default 0)")
    p.add_argument("--slice", type=int, default=None, help="Z slice for 2D runs (default: middle)")
    p.add_argument("--models", nargs="+", choices=["cellpose", "instanseg"], default=["cellpose", "instanseg"])
    p.add_argument("--modes", nargs="+", choices=["2d", "3d", "3d-stitch"], default=["2d", "3d", "3d-stitch"])
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--warmup", type=int, default=1, help="untimed runs before timing")
    p.add_argument("--repeats", type=int, default=3, help="timed runs per case")
    p.add_argument("--xy-size", type=float, default=None, help="XY pixel size in µm (default: from TIFF tags)")
    p.add_argument("--z-step", type=float, default=None, help="Z step in µm; sets Cellpose 3D anisotropy")
    p.add_argument("--stitch-threshold", type=float, default=0.5, help="IoU threshold for 3d-stitch")
    p.add_argument("--cellpose-batch", type=int, default=8)
    p.add_argument("--cellpose-bf16", choices=["auto", "on", "off"], default="auto")
    p.add_argument("--instanseg-model", default="single_channel_nuclei")
    p.add_argument(
        "--instanseg-batch", type=int, default=1,
        help="Z slices per InstanSeg forward pass (>1 failed inside the TorchScript model on the HPC)",
    )
    p.add_argument("--outdir", type=Path, default=Path("results"))
    p.add_argument("--save-masks", action="store_true", help="write label images for each case")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)

    stack = load_stack(args.image, args.channel)
    z = args.slice if args.slice is not None else stack.shape[0] // 2
    plane = stack[z]

    xy_um = args.xy_size or read_xy_pixel_size(args.image)
    if xy_um is None:
        warnings.warn("XY pixel size unknown; InstanSeg will not rescale to its training resolution.")
    if args.z_step is None:
        anisotropy = None
        if "3d" in args.modes and "cellpose" in args.models:
            warnings.warn("--z-step not given; Cellpose native 3D will assume isotropic voxels.")
    else:
        anisotropy = args.z_step / xy_um if xy_um else None

    gpu_name = torch.cuda.get_device_name(device) if device.type == "cuda" else platform.processor()
    print(f"Image: {args.image}  stack {stack.shape} {stack.dtype}, channel {args.channel}, 2D slice z={z}")
    print(f"Pixel size: xy={xy_um} µm, z={args.z_step} µm, anisotropy={anisotropy}")
    print(f"Device: {device} ({gpu_name}), torch {torch.__version__}")

    args.outdir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    results: list[Result] = []

    for name in args.models:
        print(f"\n== {name} ==")
        if name == "cellpose":
            load_s, cases = cellpose_cases(args, stack, plane, device, anisotropy)
        else:
            load_s, cases = instanseg_cases(args, stack, plane, device, xy_um)

        for mode in args.modes:
            if mode not in cases:
                print(f"  {mode}: not supported by {name}, skipping")
                continue
            shape, fn = cases[mode]
            print(f"  {mode} on {shape}")
            res = Result(name, mode, shape, load_s)
            labels = run_case(res, fn, device, args.warmup, args.repeats)
            results.append(res)
            if args.save_masks and labels is not None:
                tifffile.imwrite(args.outdir / f"{stamp}_{name}_{mode}_labels.tif", labels.astype(np.uint16))

        del cases
        if device.type == "cuda":
            torch.cuda.empty_cache()

    rows = [r.row() for r in results]
    csv_path = args.outdir / f"benchmark_{stamp}.csv"
    with open(csv_path, "w", newline="") as f:
        meta = {"device": gpu_name, "torch": torch.__version__, "image": str(args.image)}
        writer = csv.DictWriter(f, fieldnames=list(rows[0]) + list(meta))
        writer.writeheader()
        writer.writerows({**r, **meta} for r in rows)

    print("\n" + f"{'model':<10} {'mode':<10} {'median s':>9} {'mean s':>8} {'peak MB':>8} {'objects':>8}")
    for r in rows:
        print(
            f"{r['model']:<10} {r['mode']:<10} {r['median_s']!s:>9} {r['mean_s']!s:>8} "
            f"{r['peak_gpu_mem_mb']!s:>8} {r['n_objects']:>8}  {r['error']}"
        )
    print(f"\nResults written to {csv_path}")


if __name__ == "__main__":
    main()
