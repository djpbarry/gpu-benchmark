"""Compare two ladder runs of the same crops on different hardware.

    python compare_runs.py BASE.csv OTHER.csv [--out compare.csv] [--plot speedup.png]

BASE and OTHER are ladder_results.csv files from `ladder_tasks.py collect`. Cases are matched on
(crop, config, model, mode), and only cases that finished in both runs are compared.
`speedup` = OTHER median_s / BASE median_s, i.e. how many times faster BASE is. For each method
(model, mode, config) it reports the geometric mean, range and the ratio of total time; the total is
dominated by the largest crops, which is what matters for big datasets.
"""
from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path

KEY = ("crop", "config", "model", "mode")
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def load(path) -> dict[tuple, dict]:
    with open(path, newline="") as f:
        return {tuple(r[k] for k in KEY): r for r in csv.DictReader(f)
                if r.get("status") == "done" and r.get("median_s")}


def gpu(rows: dict) -> str:
    return " / ".join(sorted({r["gpu_name"] for r in rows.values() if r.get("gpu_name")})) or "?"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("base")
    p.add_argument("other")
    p.add_argument("--out", help="write the per-case comparison here")
    p.add_argument("--plot", help="write a bar chart of speedup per method here")
    p.add_argument("--config", help="plot only this config (e.g. both)")
    ns = p.parse_args()

    a, b = load(ns.base), load(ns.other)
    ga, gb = gpu(a), gpu(b)
    common = sorted(set(a) & set(b), key=lambda k: (k[2], k[3], k[1], int(float(a[k]["voxels_acquired_per_channel"]))))
    if not common:
        raise SystemExit("no case finished in both runs")
    print(f"base: {ga} ({len(a)} done)   other: {gb} ({len(b)} done)   matched: {len(common)}")

    cases, by_method = [], defaultdict(list)
    for k in common:
        ra, rb = a[k], b[k]
        sa, sb = float(ra["median_s"]), float(rb["median_s"])
        c = {"crop": k[0], "config": k[1], "model": k[2], "mode": k[3],
             "voxels": int(float(ra["voxels_acquired_per_channel"])),
             "base_s": sa, "other_s": sb, "speedup": sb / sa,
             "base_peak_gpu_mb": ra.get("peak_gpu_mem_mb", ""), "other_peak_gpu_mb": rb.get("peak_gpu_mem_mb", ""),
             "base_host_mb": ra.get("peak_host_mem_mb", ""), "other_host_mb": rb.get("peak_host_mem_mb", "")}
        for stage in ("net_s", "masks_s", "stitch_s"):
            if ra.get(stage) and rb.get(stage) and float(ra[stage]) > 0:
                c[f"{stage}_speedup"] = float(rb[stage]) / float(ra[stage])
        cases.append(c)
        by_method[(k[2], k[3], k[1])].append(c)

    print(f"\n{'model':9s} {'mode':9s} {'config':6s} {'n':>2s} {'geo-mean':>8s} {'min':>6s} {'max':>6s} "
          f"{'total':>6s} {'net':>6s} {'stitch':>6s}")
    summary = []
    for m, cs in by_method.items():
        geo = math.exp(sum(math.log(c["speedup"]) for c in cs) / len(cs))
        tot = sum(c["other_s"] for c in cs) / sum(c["base_s"] for c in cs)

        def stage(name):
            v = [c[name] for c in cs if name in c]
            return math.exp(sum(map(math.log, v)) / len(v)) if v else float("nan")

        s = {"model": m[0], "mode": m[1], "config": m[2], "n": len(cs), "geo": geo,
             "min": min(c["speedup"] for c in cs), "max": max(c["speedup"] for c in cs), "total": tot,
             "net": stage("net_s_speedup"), "stitch": stage("stitch_s_speedup")}
        summary.append(s)
        print(f"{m[0]:9s} {m[1]:9s} {m[2]:6s} {len(cs):2d} {geo:8.2f} {s['min']:6.2f} {s['max']:6.2f} "
              f"{tot:6.2f} {s['net']:6.2f} {s['stitch']:6.2f}")
    print(f"\nspeedup = {gb} time / {ga} time (>1: {ga} is faster). net and stitch: geometric mean of the stage ratios.")

    if ns.out:
        keys = list(dict.fromkeys(k for c in cases for k in c))
        with open(ns.out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys, restval="")
            w.writeheader()
            w.writerows(cases)
        print(f"per-case comparison -> {ns.out}")

    if ns.plot:
        plot(summary, ns.plot, ga, gb, ns.config)


def plot(summary: list[dict], path: str, ga: str, gb: str, config: str | None) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = {("cellpose", "2d"): "Cellpose, 2D", ("cellpose", "3d"): "Cellpose, native 3D",
             ("cellpose", "3d-stitch"): "Cellpose, 2D + stitch", ("instanseg", "2d"): "InstanSeg, 2D",
             ("instanseg", "3d-stitch"): "InstanSeg, 2D + stitch"}
    rows = [s for s in summary if config is None or s["config"] == config]
    rows.sort(key=lambda s: s["total"])
    labels = [names.get((s["model"], s["mode"]), f"{s['model']} {s['mode']}")
              + ("" if config else f" ({s['config']})") for s in rows]
    fig, ax = plt.subplots(figsize=(8, 0.6 * len(rows) + 1.8))
    fig.subplots_adjust(left=0.3, right=0.9, top=0.78, bottom=0.18)
    y = range(len(rows))
    ax.barh(list(y), [s["total"] for s in rows], height=0.55, color="#257de0", edgecolor="white", linewidth=2)
    for yi, s in zip(y, rows):
        ax.text(s["total"] + 0.03, yi, f"{s['total']:.1f}×", va="center", fontsize=10, color=INK)
    ax.axvline(1, color=INK2, linewidth=1)
    ax.set_yticks(list(y), labels)
    ax.set_xlabel(f"times faster on {ga}")
    ax.set_xlim(0, max(s["total"] for s in rows) * 1.15)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(axis="y", length=0, labelcolor=INK)
    ax.tick_params(axis="x", colors=INK2)
    ax.xaxis.label.set_color(INK2)
    fig.text(0.02, 0.97, f"Speed-up: {ga} vs {gb}", ha="left", va="top", fontsize=13, color=INK, weight="bold")
    what = {"both": "nuclei and cells", "nuclei": "nuclei only"}.get(config, config or "all configs")
    fig.text(0.02, 0.9, f"ratio of total wall time over the matched crops · one dataset · {what}",
             ha="left", va="top", fontsize=9.5, color=INK2)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"plot -> {path}")


if __name__ == "__main__":
    main()
