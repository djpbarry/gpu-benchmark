"""GPU-hours per TB across four systems, for the three methods all of them ran.

The H200 and RTX 5000 Ada slopes are read from the fitted CSVs under baselines/.
The A100 and RTX 4070 figures are this repository's published fits, which are
quoted to three significant figures and cannot be recomputed from what is here.

Usage:
  python plot_four_systems.py [--baselines baselines] [--out docs/cost_per_tb_four_systems.png]
"""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullFormatter

HERE = Path(__file__).resolve().parent

# Measured here; read from each run's scaling_fit.csv.
FIT_DIRS = {
    "NVIDIA H200 NVL": "h200-nvl",
    "RTX 5000 Ada": "rtx5000-ada",
}
# Published fits from this repository, both channels segmented.
PUBLISHED = {
    "NVIDIA A100": {("cellpose", "3d"): 543.0,
                    ("cellpose", "3d-stitch"): 64.2,
                    ("instanseg", "3d-stitch"): 5.0},
    "RTX 4070": {("cellpose", "3d"): 1391.0,
                 ("cellpose", "3d-stitch"): 142.0,
                 ("instanseg", "3d-stitch"): 4.6},
}

METHODS = [
    (("cellpose", "3d"), "Cellpose 4\nnative 3D"),
    (("cellpose", "3d-stitch"), "Cellpose 4\n2D + stitch"),
    (("instanseg", "3d-stitch"), "InstanSeg\n2D + stitch"),
]
SYSTEMS = ["NVIDIA H200 NVL", "NVIDIA A100", "RTX 5000 Ada", "RTX 4070"]
# dataviz categorical slots 1-4 (light mode), in documented order.
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600"]
TEXT, TEXT_2, GRID = "#191919", "#666666", "#d9d9d9"


def read_fit(path):
    """gpuh_per_TB_raw for the 'all' ladder, both channels, per (model, mode)."""
    out = {}
    with open(path, newline="") as fh:
        for row in csv.DictReader(fh):
            if row["ladder"] != "all" or row["task"] != "both":
                continue
            if not row["gpuh_per_TB_raw"]:
                continue
            out[(row["model"], row["mode"])] = float(row["gpuh_per_TB_raw"])
    return out


ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
ap.add_argument("--baselines", type=Path, default=HERE / "baselines",
                help="directory holding one folder per measured system")
ap.add_argument("--out", type=Path, default=HERE / "docs" / "cost_per_tb_four_systems.png")
args = ap.parse_args()

data = {}
for name, folder in FIT_DIRS.items():
    fit = args.baselines / folder / "scaling_fit.csv"
    if not fit.exists():
        raise SystemExit(f"missing {fit}; pass --baselines")
    data[name] = read_fit(fit)
data.update(PUBLISHED)

for name in SYSTEMS:
    missing = [k for k, _ in METHODS if k not in data[name]]
    if missing:
        raise SystemExit(f"{name} is missing {missing}")

fig, ax = plt.subplots(figsize=(9.2, 5.0), dpi=200)
fig.patch.set_facecolor("white")
ax.set_facecolor("white")

BAR = 0.175
GAP = 0.016  # ~2px of surface between adjacent bars at this dpi
STEP = BAR + GAP
group_y = list(range(len(METHODS)))

for si, system in enumerate(SYSTEMS):
    offset = (si - (len(SYSTEMS) - 1) / 2) * STEP
    ys = [gy + offset for gy in group_y]
    vals = [data[system][key] for key, _ in METHODS]
    ax.barh(ys, vals, height=BAR, color=COLORS[si], label=system,
            zorder=3, linewidth=0)
    for y, v in zip(ys, vals):
        txt = f"{v:,.0f}" if v >= 100 else f"{v:.1f}"
        ax.text(v * 1.06, y, txt, va="center", ha="left",
                fontsize=8.5, color=TEXT, zorder=4)

ax.set_xscale("log")
ax.set_xlim(3, 4200)
ax.xaxis.set_major_locator(FixedLocator([10, 100, 1000]))
ax.set_xticklabels(["10", "100", "1,000"], fontsize=9, color=TEXT_2)
ax.xaxis.set_minor_formatter(NullFormatter())
ax.set_yticks(group_y)
ax.set_yticklabels([label for _, label in METHODS], fontsize=10, color=TEXT)
ax.invert_yaxis()
ax.set_xlabel("GPU-hours per TB of acquired image data  (log scale)",
              fontsize=9.5, color=TEXT_2, labelpad=8)

ax.grid(axis="x", color=GRID, linewidth=0.7, zorder=0)
ax.grid(axis="x", which="minor", color=GRID, linewidth=0.4, alpha=0.6, zorder=0)
ax.set_axisbelow(True)
for side in ("top", "right", "left"):
    ax.spines[side].set_visible(False)
ax.spines["bottom"].set_color(GRID)
ax.tick_params(axis="both", length=0)

ax.set_title("GPU-hours per TB of acquired image data, by method and GPU",
             fontsize=13, color=TEXT, loc="left", pad=22, fontweight="bold")
ax.text(0, 1.035,
        "3D fluorescence nuclei + membrane segmentation, both channels; "
        "fitted slope over a size ladder",
        transform=ax.transAxes, fontsize=9, color=TEXT_2, va="bottom")

leg = ax.legend(loc="lower right", frameon=False, fontsize=9,
                handlelength=1.1, handleheight=0.9, borderpad=0.8,
                labelspacing=0.55)
for t in leg.get_texts():
    t.set_color(TEXT)

fig.text(0.013, 0.016,
         "H200 (Eddie) and RTX 5000 Ada (workstation) measured here, 90 runs each. "
         "A100 and RTX 4070 are published fits from djpbarry/gpu-benchmark.\n"
         "Native 3D was capped at 0.13 Gvox per crop on every system - a harness setting, "
         "not a measured failure; it already needed 21 GB of host RAM there.\n"
         "Its slope is therefore fitted over 4 small crops. The 2D + stitch rows are fitted "
         "over 9 sizes, up to the full 1.86 Gvox (7.5 GB) volume.",
         fontsize=7.5, color=TEXT_2, va="bottom", linespacing=1.5)

fig.subplots_adjust(left=0.135, right=0.975, top=0.845, bottom=0.265)

out = args.out
out.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(out, facecolor="white")
print(f"wrote {out}")
for key, label in METHODS:
    row = "  ".join(f"{s.split()[-1]}={data[s][key]:,.1f}" for s in SYSTEMS)
    print(f"{label.replace(chr(10), ' '):28s} {row}")
