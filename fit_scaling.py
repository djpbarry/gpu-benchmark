"""Fit time against data size for the stage 3 ladder (brief §3.3, decisions 4, 14 and 15).

Input: one or more `ladder_results.csv` from `ladder_tasks.py collect`. For each method
(model, mode, task) and each ladder it fits, by ordinary least squares,

    median_s = a + b * voxels_acquired_per_channel

and reports `a` (s), `b` as GPU-hours per teravoxel and per TB of raw data, R², the log-log
exponent (log time against log voxels; ~1 means linear), the largest size that ran and the
smallest that didn't. Ladders: `xy` (Z fixed), `z` (XY fixed), and `all` (every valid crop,
including the full volume). For `2d`, voxels are those of the one plane processed.

Rows left out of the fits, each counted in the output's `excluded` column:
  - rows whose status isn't `done` or that carry an error (failed, skipped, killed, not run);
    these still set `smallest_failed_*`;
  - InstanSeg `nuclei` rows: single_channel_nuclei finds no nuclei at 0.063 µm (decision 15).
    `--include-instanseg-nuclei` keeps them.

Fixed cost: `a` excludes model loading and file reading. The output gives
`model_load_s_median` and `fixed_cost_s` = model_load_s_median + a. Reading time grows with
the file, so it is not fixed: it is reported as throughput, `read_gb_per_s` (file size on disk /
read_s; approximate, as a `nuclei` run reads only one of the file's two channels).

Outputs in --outdir (default: next to the first input): `scaling_fit.csv`, and one log-log plot
per method, `scaling_<model>_<mode>_<task>.png` (needs matplotlib; skipped with a warning if it
is missing).

Usage: pixi run python fit_scaling.py OUTDIR/ladder_results.csv [more.csv ...] [--outdir DIR]
"""

from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

LADDERS = ("xy", "z", "all")
SECONDS_PER_HOUR = 3600.0
MIN_DISTINCT_SIZES = 2

# Reference palette, categorical slots 1-3 in fixed order; marker shape is the second encoding.
LADDER_STYLE = {
    "xy": {"color": "#257de0", "marker": "o", "label": "XY ladder (Z fixed)"},
    "z": {"color": "#f47230", "marker": "s", "label": "Z ladder (XY fixed)"},
    "full": {"color": "#00b894", "marker": "D", "label": "full volume"},
}
FAILED_COLOR = "#666666"
TEXT = "#191919"
GRID = "#e6e6e6"

OUT_FIELDS = [
    "model", "mode", "task", "channels_segmented", "ladder", "n_points", "distinct_sizes",
    "voxels_min", "voxels_max", "a_s", "b_s_per_voxel", "gpuh_per_teravoxel", "gpuh_per_TB_raw",
    "r2", "loglog_exponent", "largest_ok_voxels", "largest_ok_shape", "smallest_failed_voxels",
    "smallest_failed_shape", "smallest_failed_status", "smallest_failed_error",
    "model_load_s_median", "fixed_cost_s", "read_gb_per_s", "peak_gpu_mem_mb_max",
    "peak_host_mem_mb_max", "bytes_per_voxel_all_channels", "excluded", "note",
]


def fnum(v) -> float | None:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def read_rows(paths: list[Path]) -> list[dict]:
    rows, seen = [], {}
    for p in paths:
        with open(p, newline="") as f:
            for r in csv.DictReader(f):
                key = (r.get("crop"), r.get("config") or r.get("task"), r.get("model"), r.get("mode"))
                if key in seen:
                    print(f"warning: duplicate row for {key}; keeping the one from {p}")
                    rows[seen[key]] = r
                else:
                    seen[key] = len(rows)
                    rows.append(r)
    return rows


def ladders_of(r: dict) -> set[str]:
    names = set(filter(None, (r.get("ladders") or "").split(";")))
    return names | {"all"}


def exclusion(r: dict, include_instanseg_nuclei: bool) -> str | None:
    """Why a row is left out of the fit, or None."""
    if r.get("status", "done") != "done" or r.get("error"):
        return r.get("status") or "error"
    if fnum(r.get("median_s")) is None or fnum(r.get("voxels_acquired_per_channel")) is None:
        return "no time or size"
    if not include_instanseg_nuclei and r.get("model") == "instanseg" and r.get("task") == "nuclei":
        return "instanseg nuclei (decision 15)"
    return None


def fit(v: np.ndarray, t: np.ndarray) -> dict:
    """OLS t = a + b v, R², and the log-log slope."""
    b, a = np.polyfit(v, t, 1)
    pred = a + b * v
    ss_res = float(np.sum((t - pred) ** 2))
    ss_tot = float(np.sum((t - t.mean()) ** 2))
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    k = float(np.polyfit(np.log(v), np.log(t), 1)[0]) if np.all(t > 0) else float("nan")
    return {"a_s": float(a), "b_s_per_voxel": float(b), "r2": r2, "loglog_exponent": k}


def shape_of(r: dict) -> str:
    return r.get("shape_zyx") or ""


def summarise(key, rows: list[dict], include_instanseg_nuclei: bool) -> tuple[list[dict], list[dict]]:
    """Fit rows for one method; returns (output rows, valid points for plotting)."""
    model, mode, task = key
    valid, failed, excluded = [], [], defaultdict(int)
    for r in rows:
        why = exclusion(r, include_instanseg_nuclei)
        if why is None:
            valid.append(r)
        else:
            excluded[why] += 1
            if why not in ("instanseg nuclei (decision 15)", "no time or size"):
                failed.append(r)

    def med(col):
        xs = [x for x in (fnum(r.get(col)) for r in valid) if x is not None]
        return float(np.median(xs)) if xs else None

    def mx(col):
        xs = [x for x in (fnum(r.get(col)) for r in valid) if x is not None]
        return max(xs) if xs else None

    bpv = [fnum(r.get("bytes_acquired_all_channels")) / fnum(r.get("voxels_acquired_per_channel"))
           for r in valid if fnum(r.get("bytes_acquired_all_channels")) and fnum(r.get("voxels_acquired_per_channel"))]
    bytes_per_voxel = float(np.median(bpv)) if bpv else None
    # read_s covers the whole file (even for 2d, which segments one plane), so use its size on disk.
    readable = [r for r in valid if fnum(r.get("read_s")) and fnum(r.get("file_bytes_on_disk"))]
    read_bytes = sum(fnum(r["file_bytes_on_disk"]) for r in readable)
    read_s = sum(fnum(r["read_s"]) for r in readable)
    load = med("model_load_s")
    chans = sorted({r.get("channels_segmented") for r in valid if r.get("channels_segmented")})

    out = []
    for ladder in LADDERS:
        pts = [r for r in valid if ladder in ladders_of(r)]
        fails = [r for r in failed if ladder in ladders_of(r)]
        row = {
            "model": model, "mode": mode, "task": task, "channels_segmented": ";".join(chans),
            "ladder": ladder, "n_points": len(pts),
            "model_load_s_median": load,
            "read_gb_per_s": read_bytes / read_s / 1e9 if read_s else None,
            "peak_gpu_mem_mb_max": mx("peak_gpu_mem_mb"), "peak_host_mem_mb_max": mx("peak_host_mem_mb"),
            "bytes_per_voxel_all_channels": bytes_per_voxel,
            "excluded": "; ".join(f"{k}: {n}" for k, n in sorted(excluded.items())),
        }
        notes = []
        if pts:
            v = np.array([fnum(r["voxels_acquired_per_channel"]) for r in pts])
            t = np.array([fnum(r["median_s"]) for r in pts])
            big = pts[int(np.argmax(v))]
            row.update(voxels_min=v.min(), voxels_max=v.max(), distinct_sizes=len(set(v)),
                       largest_ok_voxels=v.max(), largest_ok_shape=shape_of(big))
            if len(set(v)) >= MIN_DISTINCT_SIZES:
                row.update(fit(v, t))
                b = row["b_s_per_voxel"]
                row["gpuh_per_teravoxel"] = b * 1e12 / SECONDS_PER_HOUR
                if bytes_per_voxel:
                    row["gpuh_per_TB_raw"] = b * (1e12 / bytes_per_voxel) / SECONDS_PER_HOUR
                if load is not None:
                    row["fixed_cost_s"] = load + row["a_s"]
                if row["a_s"] < 0:
                    notes.append("negative intercept: fit is poor at small sizes")
                if len(set(v)) == 2:
                    notes.append("only 2 sizes: R² is trivially 1")
            else:
                notes.append(f"fewer than {MIN_DISTINCT_SIZES} distinct sizes: no fit"
                             + (" (2d processes one plane, so the Z ladder has one size)" if mode == "2d" else ""))
        if fails:
            fv = [(fnum(r.get("voxels_acquired_per_channel")) or float("inf"), r) for r in fails]
            vmin, r0 = min(fv, key=lambda x: x[0])
            row.update(smallest_failed_voxels=vmin, smallest_failed_shape=shape_of(r0),
                       smallest_failed_status=r0.get("status", ""),
                       smallest_failed_error=(r0.get("error") or "")[:200])
        row["note"] = "; ".join(notes)
        out.append(row)
    return out, valid + [dict(r, _failed=True) for r in failed]


def plot(key, points: list[dict], fits: list[dict], outdir: Path) -> Path | None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("warning: matplotlib not available; plots skipped")
        return None
    model, mode, task = key
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    ok = [r for r in points if not r.get("_failed")]
    for name, st in LADDER_STYLE.items():
        if name == "full":
            sel = [r for r in ok if "full" in ladders_of(r) and not ({"xy", "z"} & ladders_of(r))]
        else:
            sel = [r for r in ok if name in ladders_of(r)]
        if not sel:
            continue
        v = [fnum(r["voxels_acquired_per_channel"]) for r in sel]
        t = [fnum(r["median_s"]) for r in sel]
        ax.scatter(v, t, s=36, marker=st["marker"], facecolor=st["color"], edgecolor="white",
                   linewidth=1.5, zorder=3, label=st["label"])
        f = next((x for x in fits if x["ladder"] == name and x.get("b_s_per_voxel") is not None), None)
        if f:
            xs = np.geomspace(min(v), max(v), 50)
            ys = f["a_s"] + f["b_s_per_voxel"] * xs
            keep = ys > 0
            ax.plot(xs[keep], ys[keep], color=st["color"], linewidth=2, zorder=2,
                    label=f"  fit: {f['gpuh_per_teravoxel']:.3g} GPU-h/Tvox, R²={f['r2']:.2f}, k={f['loglog_exponent']:.2f}")
    bad = [r for r in points if r.get("_failed") and fnum(r.get("voxels_acquired_per_channel"))]
    if bad and ok:
        ytop = max(fnum(r["median_s"]) for r in ok) * 1.6
        ax.scatter([fnum(r["voxels_acquired_per_channel"]) for r in bad], [ytop] * len(bad), marker="x",
                   s=40, color=FAILED_COLOR, linewidth=2, zorder=3, label="failed / skipped (no time)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    from matplotlib.ticker import FuncFormatter
    plain = FuncFormatter(lambda y, _: f"{y:g}")
    ax.yaxis.set_major_formatter(plain)
    ax.yaxis.set_minor_formatter(plain)
    ax.tick_params(axis="y", which="minor", labelsize=7)
    ax.set_xlabel("voxels per channel" + (" (one plane)" if mode == "2d" else ""), color=TEXT)
    ax.set_ylabel("median wall time (s)", color=TEXT)
    ax.set_title(f"{model} {mode}, task {task}", color=TEXT, loc="left", fontsize=11)
    ax.grid(True, which="major", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(fontsize=7.5, frameon=False, loc="upper left")
    fig.tight_layout()
    path = outdir / f"scaling_{model}_{mode}_{task}.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("inputs", nargs="+", type=Path)
    p.add_argument("--outdir", type=Path)
    p.add_argument("--include-instanseg-nuclei", action="store_true")
    p.add_argument("--no-plots", action="store_true")
    ns = p.parse_args()
    outdir = ns.outdir or ns.inputs[0].parent
    outdir.mkdir(parents=True, exist_ok=True)

    rows = read_rows(ns.inputs)
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        groups[(r.get("model", ""), r.get("mode", ""), r.get("task") or r.get("config", ""))].append(r)

    out = []
    for key in sorted(groups):
        fits, points = summarise(key, groups[key], ns.include_instanseg_nuclei)
        out += fits
        zero = [r for r in points if not r.get("_failed") and any(
            r.get(c) not in (None, "") and fnum(r.get(c)) == 0 for c in ("n_objects", "n_nuclei", "n_cells"))]
        if zero:
            print(f"warning: {key}: {len(zero)} fitted row(s) found 0 objects: {[r.get('crop') for r in zero]}")
        if not ns.no_plots and any(not r.get("_failed") for r in points):
            plot(key, points, fits, outdir)

    with open(outdir / "scaling_fit.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=OUT_FIELDS, restval="")
        w.writeheader()
        for r in out:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items() if k in OUT_FIELDS})

    print(f"{len(rows)} rows, {len(groups)} methods -> {outdir / 'scaling_fit.csv'}")
    print("a excludes model loading and file reading; fixed_cost_s = model_load_s_median + a. "
          "Reading scales with file size and is given as read_gb_per_s.")
    print(f"\n{'model':9s} {'mode':9s} {'task':6s} {'ladder':6s} {'n':>3s} {'GPU-h/Tvox':>11s} "
          f"{'GPU-h/TB':>9s} {'a (s)':>8s} {'R²':>5s} {'k':>5s}  note / excluded")
    for r in out:
        def g(k, fmt):
            return format(r[k], fmt) if r.get(k) is not None and r.get(k) != "" else "-"
        print(f"{r['model']:9s} {r['mode']:9s} {r['task']:6s} {r['ladder']:6s} {r['n_points']:>3d} "
              f"{g('gpuh_per_teravoxel', '11.4g')} {g('gpuh_per_TB_raw', '9.4g')} {g('a_s', '8.3g')} "
              f"{g('r2', '5.2f')} {g('loglog_exponent', '5.2f')}  {r.get('note', '')}"
              + (f" [excluded {r['excluded']}]" if r.get("excluded") else ""))


if __name__ == "__main__":
    main()
