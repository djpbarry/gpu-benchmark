"""Benchmark Cellpose and InstanSeg nuclear segmentation in 2D and 3D.

Cases (model / mode):
  cellpose  / 2d         single Z slice
  cellpose  / 3d         native 3D (do_3D=True: XY, XZ, YZ flows combined)
  cellpose  / 3d-stitch  slice-by-slice 2D, then labels stitched across Z by IoU
  instanseg / 2d         single Z slice
  instanseg / 3d-stitch  slice-by-slice 2D, then stitched across Z
InstanSeg has no native 3D model, so it is only benchmarked with "3d-stitch".

Each case's row is appended to the results CSV as soon as the case finishes, so a crash
(e.g. the process being killed for exceeding its host memory limit) loses only the case
that was running.

Baseline (A100 table in CLAUDE.md):
  pixi run python benchmark.py --z-step 1 --warmup 2 --repeats 5 --cellpose-batch 64
"""

from __future__ import annotations

import argparse
import csv
import gc
import math
import os
import platform
import statistics
import threading
import time
import traceback
import warnings
from dataclasses import dataclass, field
from datetime import datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Callable

import numpy as np
import psutil
import tifffile
import torch
from bioio import BioImage

DEFAULT_IMAGE = Path("test_data/18.06.10_Experiment.lif_7.ome.tiff")
SAMPLE_INTERVAL_S = 0.25  # 4 Hz
# InstanSeg's TorchScript model re-optimises over its first calls. On the A100, the time per
# call only became steady after about 20 calls (diagnose_instanseg_warmup.py, 2026-12-01).
INSTANSEG_MIN_WARMUP_CALLS = 20

# Column order of the results CSV. Stage 1 of the change brief; see CLAUDE.md for meanings.
FIELDS = [
    # identity
    "model", "mode", "task", "input_shape", "error",
    # timing
    "model_load_s", "read_s", "warmup", "warmup_z", "repeats",
    "mean_s", "median_s", "std_s", "min_s",
    "net_s", "masks_s", "stitch_s", "other_s",
    "cpu_s_median",
    # unit conversion
    "s_per_megavoxel", "gpuh_per_teravoxel", "gpuh_per_TB_raw",
    # memory
    "peak_gpu_mem_mb", "peak_gpu_mem_mb_reserved", "peak_host_mem_mb", "peak_host_mem_mb_process",
    # GPU utilisation (--log-gpu)
    "gpu_util_mean", "gpu_util_max", "gpu_mem_util_mean", "gpu_busy_s", "gpu_samples",
    # results
    "n_objects",
    # data
    "image", "file_bytes_on_disk", "channels_acquired", "channels_segmented", "channel_indices",
    "dtype", "bytes_per_voxel", "shape_zyx", "voxels_acquired_per_channel",
    "bytes_acquired_all_channels", "xy_um", "z_step_um", "anisotropy", "resampled_shape_zyx",
    # settings
    "cellpose_batch", "instanseg_batch", "instanseg_model", "bf16", "stitch_threshold",
    # environment
    "device", "gpu_name", "torch", "torch_version", "cuda_version",
    "cellpose_version", "instanseg_version",
    "cpu_affinity", "slurm_cpus_per_task", "torch_threads", "hostname", "slurm_job_id",
]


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


def central_slices(arr: np.ndarray, n_z: int | None) -> np.ndarray:
    """The n_z central Z slices of a (Z, Y, X) array at full XY; (Y, X) arrays are returned whole.

    Warm-up crops only Z: InstanSeg's TorchScript model specialises to the input's XY shape
    during its first calls, so warming up on a smaller XY made the timed runs slow.
    """
    if n_z is None or arr.ndim != 3 or n_z >= arr.shape[0]:
        return arr
    start = (arr.shape[0] - n_z) // 2
    return arr[start : start + n_z]


def pkg_version(name: str) -> str:
    try:
        return version(name)
    except PackageNotFoundError:
        return ""


# ----------------------------------------------------------------------- timing


def sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


class StageTimer:
    """Accumulates time spent in wrapped library calls during the current repeat.

    Wrapped functions only record while `active` is set, so warm-up runs aren't counted.
    Stages can nest (Cellpose's stitching happens inside `_compute_masks`).
    """

    def __init__(self, device: torch.device):
        self.device = device
        self.active = False
        self.totals: dict[str, float] = {}

    def reset(self) -> None:
        self.totals = {}

    def wrap(self, name: str, fn: Callable) -> Callable:
        def wrapper(*args, **kwargs):
            if not self.active:
                return fn(*args, **kwargs)
            sync(self.device)
            t0 = time.perf_counter()
            try:
                return fn(*args, **kwargs)
            finally:
                sync(self.device)
                self.totals[name] = self.totals.get(name, 0.0) + time.perf_counter() - t0

        wrapper.__wrapped__ = fn
        return wrapper


class Sampler:
    """Background thread sampling host RSS, and GPU utilisation/memory via NVML if enabled."""

    def __init__(self, nvml_handle=None, interval: float = SAMPLE_INTERVAL_S):
        self.handle = nvml_handle
        self.interval = interval
        self.proc = psutil.Process()
        self.samples: list[dict] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._t0 = 0.0

    def _sample(self) -> None:
        s = {"t_s": round(time.perf_counter() - self._t0, 3), "host_rss_mb": self.proc.memory_info().rss / 2**20}
        if self.handle is not None:
            import pynvml

            util = pynvml.nvmlDeviceGetUtilizationRates(self.handle)
            mem = pynvml.nvmlDeviceGetMemoryInfo(self.handle)
            s.update(gpu_util=util.gpu, gpu_mem_util=util.memory, gpu_mem_used_mb=mem.used / 2**20)
        self.samples.append(s)

    def _run(self) -> None:
        while not self._stop.wait(self.interval):
            self._sample()

    def start(self) -> None:
        self.samples = []
        self._stop.clear()
        self._t0 = time.perf_counter()
        self._sample()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> list[dict]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
        self._sample()
        return self.samples


def nvml_handle_for(device: torch.device):
    """NVML handle for the torch device, matched by UUID (indices differ under CUDA_VISIBLE_DEVICES)."""
    import pynvml

    pynvml.nvmlInit()
    uuid = str(torch.cuda.get_device_properties(device).uuid)
    if not uuid.startswith(("GPU-", "MIG-")):
        uuid = "GPU-" + uuid
    handle = pynvml.nvmlDeviceGetHandleByUUID(uuid)
    pynvml.nvmlDeviceGetUtilizationRates(handle)  # raises on e.g. MIG instances
    return handle


# ------------------------------------------------------------------------ cases


@dataclass
class Case:
    input: np.ndarray  # (Y, X) for 2d, (Z, Y, X) for 3d modes
    fn: Callable[[np.ndarray], np.ndarray]  # input -> labels
    resampled_shape: tuple | None = None
    bf16: bool | None = None
    # Warm-up: run at least this many model calls; calls_per_run(input) gives calls per fn run.
    min_warmup_calls: int = 0
    calls_per_run: Callable[[np.ndarray], int] | None = None


@dataclass
class Result:
    model: str
    mode: str
    input_shape: tuple
    times_s: list[float] = field(default_factory=list)
    cpu_s: list[float] = field(default_factory=list)
    stages: list[dict[str, float]] = field(default_factory=list)
    peak_alloc_mb: float | None = None
    peak_reserved_mb: float | None = None
    samples: list[dict] = field(default_factory=list)
    n_objects: int | None = None
    warmup_runs: int | None = None
    error: str = ""


def median_or_blank(values):
    return round(statistics.median(values), 4) if values else ""


def run_case(
    res: Result,
    case: Case,
    device: torch.device,
    timer: StageTimer,
    sampler: Sampler,
    warmup: int,
    warmup_z: int | None,
    repeats: int,
) -> np.ndarray | None:
    """Warm up, then time `repeats` runs of the case. Returns the last labels."""
    labels = None
    try:
        warm_input = central_slices(case.input, warmup_z)
        runs = warmup
        if case.min_warmup_calls and case.calls_per_run is not None:
            per_run = max(1, case.calls_per_run(warm_input))
            runs = max(warmup, math.ceil(case.min_warmup_calls / per_run))
            if runs > warmup:
                print(f"    warm-up extended to {runs} runs ({runs * per_run} model calls)")
        res.warmup_runs = runs
        for _ in range(runs):
            case.fn(warm_input)
            sync(device)
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)

        sampler.start()
        try:
            for i in range(repeats):
                timer.reset()
                timer.active = True
                sync(device)
                c0, t0 = time.process_time(), time.perf_counter()
                labels = case.fn(case.input)
                sync(device)
                dt, dc = time.perf_counter() - t0, time.process_time() - c0
                timer.active = False
                res.times_s.append(dt)
                res.cpu_s.append(dc)
                res.stages.append(dict(timer.totals))
                print(f"    repeat {i + 1}/{repeats}: {dt:.3f} s (cpu {dc:.1f} s)")
        finally:
            timer.active = False
            res.samples = sampler.stop()

        if device.type == "cuda":
            res.peak_alloc_mb = torch.cuda.max_memory_allocated(device) / 2**20
            res.peak_reserved_mb = torch.cuda.max_memory_reserved(device) / 2**20
        res.n_objects = int(len(np.unique(labels)) - 1)
    except Exception as e:  # keep going so one OOM doesn't kill the whole run
        res.error = f"{type(e).__name__}: {e}".splitlines()[0][:300]
        print(f"    FAILED: {res.error}")
        traceback.print_exc()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return labels


def cellpose_cases(args, stack, plane, device, anisotropy, timer):
    from cellpose import models, utils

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

    # Stage timing: CellposeModel.eval (v4) calls self._run_net then self._compute_masks, and
    # stitches 3d-stitch planes with utils.stitch3D inside _compute_masks.
    # Wrap at class level, not on the instance: a wrapper stored on the instance holds a bound
    # method, i.e. a reference cycle (model -> wrapper -> model). The model then isn't freed when
    # its cases are dropped, and its weights inflate the next model's peak GPU memory.
    cls = type(model)
    for name, attr in (("net_s", "_run_net"), ("masks_s", "_compute_masks")):
        orig = getattr(cls, attr, None)
        if orig is None:
            warnings.warn(f"CellposeModel.{attr} not found; {name} will be blank.")
        elif not hasattr(orig, "__wrapped__"):
            setattr(cls, attr, timer.wrap(name, orig))
    if not hasattr(utils.stitch3D, "__wrapped__"):
        utils.stitch3D = timer.wrap("stitch_s", utils.stitch3D)

    common = dict(batch_size=args.cellpose_batch, normalize=True)
    z, y, x = stack.shape
    resampled = (int(z * anisotropy), y, x) if anisotropy not in (None, 1.0) else None
    cases = {
        "2d": Case(plane, lambda a: model.eval(a, **common)[0], bf16=use_bf16),
        "3d": Case(
            stack,
            lambda a: model.eval(a, z_axis=0, do_3D=True, anisotropy=anisotropy, **common)[0],
            resampled_shape=resampled,
            bf16=use_bf16,
        ),
        "3d-stitch": Case(
            stack,
            lambda a: model.eval(
                a, z_axis=0, do_3D=False, stitch_threshold=args.stitch_threshold, **common
            )[0],
            bf16=use_bf16,
        ),
    }
    return load_s, cases


def instanseg_cases(args, stack, plane, device, xy_um, timer):
    from cellpose import utils
    from instanseg import InstanSeg

    t0 = time.perf_counter()
    model = InstanSeg(args.instanseg_model, device=str(device), verbosity=0)
    sync(device)
    load_s = time.perf_counter() - t0
    print(f"  InstanSeg '{args.instanseg_model}' loaded in {load_s:.2f} s")

    if not hasattr(utils.stitch3D, "__wrapped__"):
        utils.stitch3D = timer.wrap("stitch_s", utils.stitch3D)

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

    # net_s for InstanSeg covers the whole model call, including its internal post-processing.
    segment = timer.wrap("net_s", segment)

    warm = dict(min_warmup_calls=INSTANSEG_MIN_WARMUP_CALLS)
    cases = {
        "2d": Case(plane, lambda a: segment(a[None])[0], calls_per_run=lambda a: 1, **warm),
        "3d-stitch": Case(
            stack,
            lambda a: utils.stitch3D(segment(a), stitch_threshold=args.stitch_threshold),
            calls_per_run=lambda a: math.ceil(a.shape[0] / args.instanseg_batch),
            **warm,
        ),
    }
    return load_s, cases


# ---------------------------------------------------------------------- results


def build_row(res: Result, case: Case | None, ctx: dict, load_s: float) -> dict:
    t = res.times_s
    med = statistics.median(t) if t else None
    shape_zyx = (1, *res.input_shape) if len(res.input_shape) == 2 else tuple(res.input_shape)
    voxels = int(np.prod(shape_zyx))
    bytes_all = voxels * ctx["channels_acquired"] * ctx["bytes_per_voxel"]

    stage_names = ("net_s", "masks_s", "stitch_s")
    stage_meds = {}
    for name in stage_names:
        vals = [s[name] for s in res.stages if name in s]
        stage_meds[name] = median_or_blank(vals) if len(vals) == len(res.stages) else ""
    other = ""
    if res.stages and stage_meds["net_s"] != "" and (res.model == "instanseg" or stage_meds["masks_s"] != ""):
        # Time outside the wrapped stages (e.g. normalisation, format conversion).
        # Cellpose: stitch_s is nested in masks_s. InstanSeg: stitch_s is separate from net_s.
        per_rep = []
        for dt, s in zip(t, res.stages):
            inside = s.get("net_s", 0) + s.get("masks_s", 0)
            if res.model == "instanseg":
                inside += s.get("stitch_s", 0)
            per_rep.append(dt - inside)
        other = median_or_blank(per_rep)

    gpu = [s for s in res.samples if "gpu_util" in s]
    util_mean = statistics.mean(s["gpu_util"] for s in gpu) if gpu else None

    row = {
        "model": res.model,
        "mode": res.mode,
        "task": "nuclei",
        "input_shape": "x".join(map(str, res.input_shape)),
        "error": res.error,
        "model_load_s": round(load_s, 3),
        "read_s": round(ctx["read_s"], 3),
        "warmup": res.warmup_runs if res.warmup_runs is not None else ctx["warmup"],
        "warmup_z": ctx["warmup_z"],
        "repeats": len(t),
        "mean_s": round(statistics.mean(t), 4) if t else "",
        "median_s": round(med, 4) if t else "",
        "std_s": round(statistics.stdev(t), 4) if len(t) > 1 else "",
        "min_s": round(min(t), 4) if t else "",
        **stage_meds,
        "other_s": other,
        "cpu_s_median": median_or_blank(res.cpu_s),
        "s_per_megavoxel": round(med / voxels * 1e6, 6) if t else "",
        "gpuh_per_teravoxel": round(med / voxels * 1e12 / 3600, 3) if t else "",
        "gpuh_per_TB_raw": round(med / bytes_all * 1e12 / 3600, 3) if t else "",
        "peak_gpu_mem_mb": round(res.peak_alloc_mb, 1) if res.peak_alloc_mb is not None else "",
        "peak_gpu_mem_mb_reserved": round(res.peak_reserved_mb, 1) if res.peak_reserved_mb is not None else "",
        "peak_host_mem_mb": round(max(s["host_rss_mb"] for s in res.samples), 1) if res.samples else "",
        "peak_host_mem_mb_process": ctx["ru_maxrss_mb"](),
        "gpu_util_mean": round(util_mean, 1) if gpu else "",
        "gpu_util_max": max(s["gpu_util"] for s in gpu) if gpu else "",
        "gpu_mem_util_mean": round(statistics.mean(s["gpu_mem_util"] for s in gpu), 1) if gpu else "",
        "gpu_busy_s": round(med * util_mean / 100, 4) if gpu and t else "",
        "gpu_samples": len(gpu) if gpu else "",
        "n_objects": res.n_objects if res.n_objects is not None else "",
        "shape_zyx": "x".join(map(str, shape_zyx)),
        "voxels_acquired_per_channel": voxels,
        "bytes_acquired_all_channels": bytes_all,
        "resampled_shape_zyx": "x".join(map(str, case.resampled_shape)) if case and case.resampled_shape else "",
        "bf16": case.bf16 if case and case.bf16 is not None else "",
    }
    for k in FIELDS:
        if k not in row:
            row[k] = ctx.get(k, "")
    return row


class CsvWriter:
    """Appends one row per case and flushes immediately."""

    def __init__(self, path: Path):
        self.path = path
        self._f = open(path, "w", newline="")
        self._w = csv.DictWriter(self._f, fieldnames=FIELDS, extrasaction="ignore")
        self._w.writeheader()
        self._f.flush()

    def write(self, row: dict) -> None:
        self._w.writerow(row)
        self._f.flush()
        os.fsync(self._f.fileno())

    def close(self) -> None:
        self._f.close()


def write_samples(path: Path, samples: list[dict]) -> None:
    if not samples:
        return
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(samples[0]))
        w.writeheader()
        w.writerows(samples)


# ------------------------------------------------------------------------- main


def positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return value


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--image", type=Path, default=DEFAULT_IMAGE)
    p.add_argument("--channel", type=int, default=0, help="nuclear channel index (default 0)")
    p.add_argument("--slice", type=int, default=None, help="Z slice for 2D runs (default: middle)")
    p.add_argument("--models", nargs="+", choices=["cellpose", "instanseg"], default=["cellpose", "instanseg"])
    p.add_argument("--modes", nargs="+", choices=["2d", "3d", "3d-stitch"], default=["2d", "3d", "3d-stitch"])
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--warmup", type=int, default=1, help="untimed runs before timing")
    p.add_argument(
        "--warmup-z", type=positive_int, default=None, metavar="N",
        help="warm up 3D modes on the N central Z slices (full XY) instead of the whole stack; 2d is unaffected",
    )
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
    p.add_argument(
        "--log-gpu", action="store_true",
        help="sample GPU utilisation/memory (NVML, 4 Hz) during timed repeats; writes per-case sample CSVs",
    )
    p.add_argument("--outdir", type=Path, default=Path("results"))
    p.add_argument("--save-masks", action="store_true", help="write label images (uint32) for each case")
    return p.parse_args()


def ru_maxrss_mb() -> float | str:
    """Process-lifetime peak RSS (Linux only). Equals the per-case peak only for one-case runs."""
    try:
        import resource

        return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)  # KiB on Linux
    except ImportError:
        return ""


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)

    img = BioImage(args.image)
    t0 = time.perf_counter()
    stack = load_stack(args.image, args.channel)
    read_s = time.perf_counter() - t0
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
    print(f"Pixel size: xy={xy_um} um, z={args.z_step} um, anisotropy={anisotropy}")
    print(f"Device: {device} ({gpu_name}), torch {torch.__version__}")

    nvml = None
    if args.log_gpu:
        if device.type != "cuda":
            warnings.warn("--log-gpu needs a CUDA device; GPU sampling disabled.")
        else:
            try:
                nvml = nvml_handle_for(device)
            except Exception as e:
                warnings.warn(f"NVML unavailable ({type(e).__name__}: {e}); GPU sampling disabled.")
    sampler = Sampler(nvml)
    timer = StageTimer(device)

    try:
        affinity = len(os.sched_getaffinity(0))
    except AttributeError:
        affinity = os.cpu_count()

    ctx = {
        "read_s": read_s,
        "warmup": args.warmup,
        "warmup_z": args.warmup_z if args.warmup_z is not None else "",
        "ru_maxrss_mb": ru_maxrss_mb,
        "image": str(args.image),
        "file_bytes_on_disk": args.image.stat().st_size,
        "channels_acquired": img.dims.C,
        "channels_segmented": 1,
        "channel_indices": str(args.channel),
        "dtype": str(stack.dtype),
        "bytes_per_voxel": stack.dtype.itemsize,
        "xy_um": xy_um if xy_um is not None else "",
        "z_step_um": args.z_step if args.z_step is not None else "",
        "anisotropy": anisotropy if anisotropy is not None else "",
        "cellpose_batch": args.cellpose_batch,
        "instanseg_batch": args.instanseg_batch,
        "instanseg_model": args.instanseg_model,
        "stitch_threshold": args.stitch_threshold,
        "device": gpu_name,
        "gpu_name": gpu_name,
        "torch": torch.__version__,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda or "",
        "cellpose_version": pkg_version("cellpose"),
        "instanseg_version": pkg_version("instanseg-torch"),
        "cpu_affinity": affinity,
        "slurm_cpus_per_task": os.environ.get("SLURM_CPUS_PER_TASK", ""),
        "torch_threads": torch.get_num_threads(),
        "hostname": platform.node(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID", ""),
    }

    args.outdir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    csv_path = args.outdir / f"benchmark_{stamp}.csv"
    writer = CsvWriter(csv_path)
    rows: list[dict] = []

    try:
        for name in args.models:
            print(f"\n== {name} ==")
            try:
                if name == "cellpose":
                    load_s, cases = cellpose_cases(args, stack, plane, device, anisotropy, timer)
                else:
                    load_s, cases = instanseg_cases(args, stack, plane, device, xy_um, timer)
            except Exception as e:  # e.g. model download failure: record it and move on
                err = f"model load failed: {type(e).__name__}: {e}".splitlines()[0][:300]
                print(f"  {err}")
                traceback.print_exc()
                supported = {"cellpose": ("2d", "3d", "3d-stitch"), "instanseg": ("2d", "3d-stitch")}[name]
                for mode in args.modes:
                    if mode in supported:
                        shape = plane.shape if mode == "2d" else stack.shape
                        row = build_row(Result(name, mode, shape, error=err), None, ctx, float("nan"))
                        writer.write(row)
                        rows.append(row)
                continue

            case = None
            for mode in args.modes:
                if mode not in cases:
                    print(f"  {mode}: not supported by {name}, skipping")
                    continue
                case = cases[mode]
                print(f"  {mode} on {case.input.shape}")
                res = Result(name, mode, case.input.shape)
                labels = run_case(
                    res, case, device, timer, sampler, args.warmup, args.warmup_z, args.repeats
                )
                row = build_row(res, case, ctx, load_s)
                writer.write(row)
                rows.append(row)
                if nvml is not None:
                    write_samples(args.outdir / f"{stamp}_{name}_{mode}_gpu.csv", res.samples)
                if args.save_masks and labels is not None:
                    tifffile.imwrite(args.outdir / f"{stamp}_{name}_{mode}_labels.tif", labels.astype(np.uint32))

            # Drop every reference to this model's cases (the loop variable included) before
            # collecting, so its weights are off the GPU before the next model is measured.
            del cases, case
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
    finally:
        writer.close()

    print(
        "\n" + f"{'model':<10} {'mode':<10} {'median s':>9} {'net s':>8} {'masks s':>8} {'stitch s':>8} "
        f"{'GPU MB':>8} {'host MB':>8} {'util %':>7} {'objects':>8}"
    )
    for r in rows:
        print(
            f"{r['model']:<10} {r['mode']:<10} {r['median_s']!s:>9} {r['net_s']!s:>8} {r['masks_s']!s:>8} "
            f"{r['stitch_s']!s:>8} {r['peak_gpu_mem_mb']!s:>8} {r['peak_host_mem_mb']!s:>8} "
            f"{r['gpu_util_mean']!s:>7} {r['n_objects']!s:>8}  {r['error']}"
        )
    print(f"\nResults written to {csv_path}")


if __name__ == "__main__":
    main()
