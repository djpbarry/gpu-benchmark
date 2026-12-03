"""Summary figures for the README from a ladder run.

    python plot_results.py LADDER_RESULTS.csv SCALING_FIT.csv [--outdir docs] [--config both]

Writes two PNGs:
  cost_per_tb.png  GPU-hours per TB of raw data for each 3D method (slope of the `all` fit)
  scaling.png      wall time against raw data size, with the fitted lines

Only `3d` and `3d-stitch` methods are drawn, for one configuration (`both` = nuclei and cells
by default). The subtitle names the GPU and the dataset, because the numbers hold only for those.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

# (model, mode) -> label, colour. Colours follow the entity in both figures.
METHODS = {
    ("cellpose", "3d"): ("Cellpose, native 3D", "#f47230"),
    ("cellpose", "3d-stitch"): ("Cellpose, 2D + stitch", "#257de0"),
    ("instanseg", "3d-stitch"): ("InstanSeg, 2D + stitch", "#00b894"),
}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
CONFIG_LABEL = {"both": "nuclei and cells", "nuclei": "nuclei only"}


def read(path) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def style(ax) -> None:
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelcolor=INK2)
    ax.xaxis.label.set_color(INK2)
    ax.yaxis.label.set_color(INK2)


def titles(fig, title: str, subtitle: str) -> None:
    fig.text(0.02, 0.97, title, ha="left", va="top", fontsize=13, color=INK, weight="bold")
    fig.text(0.02, 0.905, subtitle, ha="left", va="top", fontsize=9.5, color=INK2)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("results", help="ladder_results.csv from ladder_tasks.py collect")
    p.add_argument("fit", help="scaling_fit.csv from fit_scaling.py")
    p.add_argument("--outdir", default="docs")
    p.add_argument("--config", default="both", choices=sorted(CONFIG_LABEL))
    p.add_argument("--dataset", default="BioImage Archive S-BIAD1026, volume 420",
                   help="dataset name for the subtitle")
    ns = p.parse_args()

    rows = [r for r in read(ns.results) if r.get("status") == "done" and r.get("config") == ns.config]
    fits = {(f["model"], f["mode"]): f for f in read(ns.fit)
            if f["ladder"] == "all" and f["task"] == ns.config and f.get("gpuh_per_TB_raw")}
    gpus = sorted({r["gpu_name"] for r in rows if r.get("gpu_name")})
    sub = f"{' / '.join(gpus) or 'unknown GPU'} · one dataset: {ns.dataset} · {CONFIG_LABEL[ns.config]}"
    out = Path(ns.outdir)
    out.mkdir(parents=True, exist_ok=True)
    methods = [m for m in METHODS if m in fits]
    if not methods:
        raise SystemExit(f"no 3D fits for config {ns.config!r} in {ns.fit}")

    # ---- cost per TB: horizontal bars, most expensive at the top
    methods_by_cost = sorted(methods, key=lambda m: float(fits[m]["gpuh_per_TB_raw"]))
    vals = [float(fits[m]["gpuh_per_TB_raw"]) for m in methods_by_cost]
    fig, ax = plt.subplots(figsize=(8, 0.75 * len(methods) + 1.6))
    fig.subplots_adjust(left=0.27, right=0.9, top=0.78, bottom=0.2)
    y = np.arange(len(methods_by_cost))
    ax.barh(y, vals, height=0.55, color=[METHODS[m][1] for m in methods_by_cost], edgecolor="white", linewidth=2)
    for yi, v in zip(y, vals):
        ax.text(v + max(vals) * 0.01, yi, f"{v:.3g}", va="center", ha="left", fontsize=10, color=INK)
    ax.set_yticks(y, [METHODS[m][0] for m in methods_by_cost], color=INK)
    ax.set_xlabel("GPU-hours per TB of raw data (lower is better)")
    ax.set_xlim(0, max(vals) * 1.12)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    style(ax)
    ax.tick_params(axis="y", length=0, labelcolor=INK)
    titles(fig, "GPU cost of 3D segmentation", sub)
    note = [f"{METHODS[m][0]}: fitted on crops up to {float(fits[m]['largest_ok_voxels']) / 1e6:.0f} M voxels"
            for m in methods if m[1] == "3d"]
    if note:
        fig.text(0.02, 0.03, "; ".join(note) + " (native 3D was not run on larger crops).",
                 fontsize=8.5, color=INK2)
    fig.savefig(out / "cost_per_tb.png", dpi=150)
    plt.close(fig)

    # ---- scaling: time against raw data size, log-log
    fig, ax = plt.subplots(figsize=(8, 5.2))
    fig.subplots_adjust(left=0.11, right=0.78, top=0.83, bottom=0.12)
    for m in methods:
        label, colour = METHODS[m]
        pts = sorted((float(r["bytes_acquired_all_channels"]) / 1e9, float(r["median_s"]))
                     for r in rows if (r["model"], r["mode"]) == m and r.get("median_s"))
        if not pts:
            continue
        gb, s = np.array(pts).T
        f = fits[m]
        bpv = float(f["bytes_per_voxel_all_channels"])
        xs = np.geomspace(gb.min(), gb.max(), 100)
        ax.plot(xs, float(f["a_s"]) + float(f["b_s_per_voxel"]) * xs * 1e9 / bpv, color=colour, linewidth=2)
        ax.scatter(gb, s, s=45, color=colour, edgecolor="white", linewidth=1.5, zorder=3, label=label)
        ax.text(xs[-1] * 1.12, s[-1], label, va="center", ha="left", fontsize=9.5, color=INK)
    ax.set_xscale("log")
    ax.set_yscale("log")
    plain = matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}")
    ax.xaxis.set_major_formatter(plain)
    ax.yaxis.set_major_formatter(plain)
    ax.set_xlabel("raw data per job (GB)")
    ax.set_ylabel("wall time with the GPU allocated (s)")
    ax.grid(which="major", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    style(ax)
    ax.legend(frameon=False, fontsize=9, loc="upper left", labelcolor=INK)
    titles(fig, "How time grows with data size", sub + "\npoints: measured crops; lines: linear fit (time = a + b × size)")
    fig.savefig(out / "scaling.png", dpi=150)
    plt.close(fig)
    print(f"wrote {out / 'cost_per_tb.png'} and {out / 'scaling.png'}")


if __name__ == "__main__":
    main()
